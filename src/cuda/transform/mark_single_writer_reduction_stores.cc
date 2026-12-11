/*!
 * \file mark_single_writer_reduction_stores.cc
 * \brief Select a publisher for row statistics in a replicated CUDA epilogue.
 */
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/op_attr_types.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cuda/target_utils.h"
#include "op/builtin.h"
#include "op/reduce.h"
#include "op/reducer.h"
#include "op/utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {
namespace {

using namespace tirx;
using namespace ffi;

// A later read through the output (even by the same thread) could require
// synchronization after changing its writer. Accept only a parameter with a
// single plain store and no reads, pointer escapes, or aliasing annotations.
class OutputUses : public StmtExprVisitor {
public:
  bool ambiguous = false;
  std::unordered_map<const VarNode *, int> stores;
  std::unordered_set<const VarNode *> used;

  void VisitExpr_(const VarNode *op) final { used.insert(op); }
  void VisitExpr_(const BufferLoadNode *op) final {
    used.insert(op->buffer->data.get());
    if (op->predicate)
      VisitExpr(*op->predicate);
    StmtExprVisitor::VisitExpr_(op);
  }
  void VisitStmt_(const BufferStoreNode *op) final {
    ++stores[op->buffer->data.get()];
    if (op->predicate)
      VisitExpr(*op->predicate);
    StmtExprVisitor::VisitStmt_(op);
  }
  void VisitStmt_(const SBlockNode *op) final {
    for (const Buffer &b : op->alloc_buffers) {
      ambiguous |= !allocations_.insert(b->data.get()).second;
    }
    ambiguous |= !op->match_buffers.empty() ||
                 op->annotations.count(attr::kNonRestrictParams);
    StmtExprVisitor::VisitStmt_(op);
  }
  void VisitStmt_(const AllocBufferNode *op) final {
    ambiguous |= op->annotations.count(tirx::attr::kVolatile);
    StmtExprVisitor::VisitStmt_(op);
  }
  void VisitStmt_(const AttrStmtNode *op) final {
    ambiguous |= op->attr_key == attr::volatile_scope;
    StmtExprVisitor::VisitStmt_(op);
  }

private:
  std::unordered_set<const VarNode *> allocations_;
};

using Buffers = std::unordered_set<const BufferNode *>;

class ReductionStoreMarker : public StmtMutator {
public:
  static PrimFunc Run(PrimFunc func, int warp_size) {
    if (func->GetAttr<Array<Var>>(attr::kNonRestrictParams) ||
        func->GetAttr<Array<Integer>>("tl.host_mapped_params") ||
        !func->GetAttr<Bool>(tirx::attr::kNoAlias).value_or(Bool(true)))
      return func;
    ReductionStoreMarker marker;
    OutputUses uses;
    uses(func->body);
    if (uses.ambiguous)
      return func;
    for (const auto &[param, buf] : func->buffer_map) {
      if (IsGlobalBuffer(buf) && buf->dtype.is_scalar() &&
          buf->dtype.bits() >= 8 && uses.stores[buf->data.get()] == 1 &&
          !uses.used.count(buf->data.get()) && !uses.used.count(param.get())) {
        marker.outputs_.insert(buf.get());
      }
    }
    if (!marker.outputs_.empty())
      marker.FindEpilogues(func->body, warp_size);
    if (!marker.marked_.empty()) {
      auto body = marker(func->body);
      func.CopyOnWrite()->body = std::move(body);
    }
    return func;
  }

private:
  // Follow only the unconditional, one-dimensional CTA launch. Looking for
  // an arbitrary nested SeqStmt could select a replica excluded by a
  // surrounding predicate or a warp-specialized execution scope.
  void FindEpilogues(Stmt body, int warp_size) {
    Var block;
    PrimExpr threads;
    LayoutMap layouts;
    Buffers allocated;
    while (true) {
      if (auto *r = body.as<SBlockRealizeNode>()) {
        if (!is_one(r->predicate) || !r->iter_values.empty() || r->block->init)
          return;
        if (auto map = r->block->annotations.Get(attr::kLayoutMap)) {
          layouts = Downcast<LayoutMap>(*map);
        }
        for (const Buffer &b : r->block->alloc_buffers)
          allocated.insert(b.get());
        body = r->block->body;
      } else if (auto *a = body.as<AttrStmtNode>()) {
        if (a->attr_key != tirx::attr::thread_extent)
          return;
        auto iv = Downcast<IterVar>(a->node);
        if (iv->thread_tag == "blockIdx.x") {
          block = iv->var;
          analyzer_.Bind(block, Range::FromMinExtent(0, a->value));
        } else if (iv->thread_tag == "threadIdx.x") {
          threads = a->value;
        } else if (!is_one(a->value)) {
          return;
        }
        body = a->body;
      } else {
        break;
      }
    }
    auto *seq = body.as<SeqStmtNode>();
    if (!seq || !threads.defined() || !block.defined())
      return;
    Buffers reduced;
    for (const Stmt &stmt : seq->seq) {
      auto *eval = stmt.as<EvaluateNode>();
      auto *call = eval ? eval->value.as<CallNode>() : nullptr;
      if (call && call->op.same_as(ReduceOp::Get())) {
        auto reduce = Downcast<ReduceOp>(ParseOperator(stmt));
        reduced.erase(reduce->dst.get());
        if (allocated.count(reduce->dst.get()) && IsFullRowSum(reduce, layouts))
          reduced.insert(reduce->dst.get());
        continue;
      }
      if (auto *loop = stmt.as<ForNode>(); loop && !reduced.empty()) {
        InspectLoop(*loop, layouts, allocated, reduced, block, threads,
                    warp_size);
      }
      // An intervening statement may overwrite a reduction result or change
      // which threads participate. Only adjacent reductions feed this loop.
      reduced.clear();
    }
  }

  bool IsFullRowSum(const ReduceOp &reduce, const LayoutMap &layouts) {
    // The floating-point case covers FP32 sums. Other collectives can
    // distinguish operands that compare equal (e.g. signed zeros in a
    // comparator-based min/max).
    DataType dtype = reduce->dst->dtype;
    if (!reduce->clear || !reduce->type->IsSum() ||
        !(dtype == DataType::Float(32) || dtype.is_int() || dtype.is_uint()) ||
        !IsFragmentBuffer(reduce->src) || !IsFragmentBuffer(reduce->dst) ||
        reduce->src->shape.size() != 2 || reduce->dim != 1 ||
        reduce->dst->shape.size() != 1)
      return false;
    auto layout = layouts.Get(reduce->src);
    auto *src = layout ? (*layout).as<FragmentNode>() : nullptr;
    if (!src || src->IsInstance<PartialFragmentNode>() ||
        !is_one(src->ReplicateExtent()))
      return false;
    // A partial write or pre-existing replica group does not establish the
    // value of every physical copy of the destination row.
    for (const auto &region : {reduce->srcRegion_, reduce->dstRegion_}) {
      for (size_t i = 0; i < region->region.size(); ++i) {
        const Range &axis = region->region[i];
        if (!is_zero(axis->min) ||
            !analyzer_.CanProveEqual(axis->extent, region->buffer->shape[i]))
          return false;
      }
    }
    return true;
  }

  void InspectLoop(const ForNode &loop, const LayoutMap &layouts,
                   const Buffers &allocated, const Buffers &reduced,
                   const Var &block, const PrimExpr &threads, int warp_size) {
    auto layout = loop.annotations.Get(attr::kParallelLoopLayout);
    auto *frag = layout ? (*layout).as<FragmentNode>() : nullptr;
    auto *seq = loop.body.as<SeqStmtNode>();
    if (!seq || loop.kind != ForKind::kParallel || !is_zero(loop.min) ||
        (loop.step && !is_one(*loop.step)) || !frag ||
        frag->IsInstance<PartialFragmentNode>() || frag->InputDim() != 1 ||
        !frag->ThreadRange().defined() || !is_zero(frag->ThreadRange()->min) ||
        !analyzer_.CanProveEqual(frag->ThreadRange()->extent, threads) ||
        !analyzer_.CanProveEqual(frag->InputShape()[0], loop.extent) ||
        !analyzer_.CanProve(frag->ReplicateExtent() > warp_size) ||
        loop.annotations.count(attr::kParallelLoopPredicate) ||
        loop.annotations.count(attr::kParallelLoopRequiresPaddingGuard))
      return;

    analyzer_.Bind(loop.loop_var, Range::FromMinExtent(loop.min, loop.extent));
    auto same_layout = [&](const Buffer &buf) {
      auto l = layouts.Get(buf);
      auto *other = l ? (*l).as<FragmentNode>() : nullptr;
      return IsFragmentBuffer(buf) && buf->shape.size() == 1 &&
             analyzer_.CanProveEqual(buf->shape[0], loop.extent) && other &&
             !other->IsInstance<PartialFragmentNode>() &&
             other->InputDim() == 1 &&
             analyzer_.CanProveEqual(other->InputShape()[0], loop.extent) &&
             other->ThreadRange().defined() && frag->IsEqual(other);
    };
    Buffers known;
    for (auto *b : reduced) {
      if (same_layout(GetRef<Buffer>(b)))
        known.insert(b);
    }
    if (known.empty())
      return;

    std::vector<const BufferStoreNode *> candidates;
    bool computed_fragment = false;
    for (const Stmt &s : seq->seq) {
      auto *store = s.as<BufferStoreNode>();
      if (!store || store->predicate || store->indices.size() != 1 ||
          SideEffect(store->indices[0]) != CallEffectKind::kPure ||
          !IsRowValue(store->value, known, loop.loop_var))
        return;
      const Buffer &b = store->buffer;
      if (allocated.count(b.get()) && same_layout(b) && candidates.empty() &&
          analyzer_.CanProveEqual(store->indices[0], loop.loop_var)) {
        known.insert(b.get());
        computed_fragment = true;
      } else if (outputs_.count(b.get()) && b->shape.size() == 1 &&
                 (b->strides.empty() || is_one(b->strides[0])) &&
                 analyzer_.CanProveEqual(store->indices[0],
                                         block * loop.extent + loop.loop_var)) {
        candidates.push_back(store);
      } else {
        return;
      }
    }
    if (computed_fragment)
      marked_.insert(candidates.begin(), candidates.end());
  }

  // Keep the proof local: every loaded element must be the same logical row
  // of a completed reduction or a value computed from it in this loop.
  bool IsRowValue(const PrimExpr &value, const Buffers &known, const Var &row) {
    bool safe = true, reads_row = false;
    PostOrderVisit(value, [&](const ObjectRef &node) {
      if (auto *load = node.as<BufferLoadNode>()) {
        reads_row = true;
        safe &= !load->predicate && known.count(load->buffer.get()) &&
                load->indices.size() == 1 &&
                analyzer_.CanProveEqual(load->indices[0], row);
      } else if (auto *call = node.as<CallNode>()) {
        safe &= call->op.same_as(Op::Get("tirx.rsqrt"));
      } else {
        safe &= node.same_as(row) || node.as<IntImmNode>() ||
                node.as<FloatImmNode>() || node.as<CastNode>() ||
                node.as<AddNode>() || node.as<SubNode>() ||
                node.as<MulNode>() || node.as<DivNode>();
      }
    });
    return safe && reads_row;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto stmt = GetRef<Stmt>(op);
    if (marked_.count(op))
      return AttrStmt(op->buffer->data, attr::kParallelMultiplicity, 1, stmt,
                      op->span);
    return stmt;
  }

  arith::Analyzer analyzer_;
  Buffers outputs_;
  std::unordered_set<const BufferStoreNode *> marked_;
};

tvm::transform::Pass MarkSingleWriterReductionStores() {
  auto pass = [](PrimFunc f, const IRModule &,
                 const tvm::transform::PassContext &) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target || !TargetIsCuda(*target) || TargetIsCuTeDSL(*target))
      return f;
    return ReductionStoreMarker::Run(std::move(f),
                                     TargetCudaGetWarpSize(*target));
  };
  return tirx::transform::CreatePrimFuncPass(
      pass, 0, "tl.MarkSingleWriterReductionStores", {});
}
} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.cuda.transform.MarkSingleWriterReductionStores",
                        MarkSingleWriterReductionStores);
}

} // namespace tl
} // namespace tvm
