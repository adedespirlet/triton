#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "TritonAMDGPUTransforms/Passes.h"
#include "Utility.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Pass/PassManager.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/Utility/CommonUtils.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir;
// using ::mlir::triton::gpu::SharedEncodingAttr;

namespace ttg = mlir::triton::gpu;
namespace tt = mlir::triton;
namespace ttng = ::mlir::triton::nvidia_gpu;

namespace {

Value getBarrierField(triton::TritonLLVMOpBuilder builder,
                      SharedMemoryObject barrierSmemObj, int fieldIndex) {
  OpBuilder b = *builder.builder;
  auto i32ty = b.getIntegerType(32);
  auto baseAddr = barrierSmemObj.getBase();
  return builder.gep(baseAddr.getType(), i32ty, baseAddr,
                     builder.i32_val(fieldIndex));
}

Value getPhaseBaseAddress(TritonLLVMOpBuilder builder,
                          SharedMemoryObject barrierSmemObj) {
  return getBarrierField(builder, barrierSmemObj, 1);
}

Value getCountBaseAddress(TritonLLVMOpBuilder builder,
                          SharedMemoryObject barrierSmemObj) {
  return getBarrierField(builder, barrierSmemObj, 0);
}

struct InitBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::InitBarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::InitBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    MLIRContext *ctx = rewriter.getContext();

    auto barrierSmemObj = LLVM::getSharedMemoryObjectFromStruct(
        op.getLoc(), adaptor.getAlloc(),
        typeConverter->convertType(op.getAlloc().getType().getElementType()),
        rewriter);
    int count = op.getCount();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto countBaseAddr = getCountBaseAddress(b, barrierSmemObj);
    auto phaseBaseAddr = getPhaseBaseAddress(b, barrierSmemObj);

    // Set countVal to count -1 because we use DS_DEC_RTN which does count -= 1
    // and wraps around when post dec value reaches -1. For example,
    // initializing count to 2 will allow 3 arrives (2->1->0->-1) before the
    // value gets reset to 2
    Value countVal = b.i32_val(count - 1);
    Value phaseVal = b.i32_val(0);
    b.store(countVal, countBaseAddr);
    b.store(phaseVal, phaseBaseAddr);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ArriveBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::ArriveBarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::ArriveBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    auto barrierSmemObj = LLVM::getSharedMemoryObjectFromStruct(
        op.getLoc(), adaptor.getAlloc(),
        typeConverter->convertType(op.getAlloc().getType().getElementType()),
        rewriter);

    auto count = op.getCount();

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    // Use the AMDGCN barrier arrive intrinsic
    LLVM::createLLVMIntrinsicCallOp(
        rewriter, loc, "llvm.amdgcn.ds.atomic.barrier.arrive.rtn.b64", i64_ty,
        {barrierSmemObj.getBase(), b.i64_val(count)});

    rewriter.eraseOp(op);
    return success();
  }
};

struct ReadBarrierPhaseOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::ReadBarrierPhaseOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::ReadBarrierPhaseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    auto barrierSmemObj = LLVM::getSharedMemoryObjectFromStruct(
        op.getLoc(), adaptor.getAlloc(),
        typeConverter->convertType(op.getAlloc().getType().getElementType()),
        rewriter);

    auto countBaseAddr = barrierSmemObj.getBase();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto phaseBaseAddr = getPhaseBaseAddress(b, barrierSmemObj);

    auto res = b.load(i32_ty, phaseBaseAddr);

    // gfx12 uses a separate LDS counter; let the target-specific lowering
    // select s_wait_dscnt instead of the legacy s_waitcnt instruction.
    triton::amdgpu::MemoryCounterWaitOp::create(rewriter, loc, nullptr, nullptr,
                                                rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, res);
    return success();
  }
};

struct LdsWriteDrainOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::LdsWriteDrainOp> {
  LdsWriteDrainOpConversion(LLVMTypeConverter &typeConverter,
                            const mlir::triton::AMD::TargetInfo &targetInfo,
                            PatternBenefit benefit)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(targetInfo) {
  }

  LogicalResult
  matchAndRewrite(triton::amdgpu::LdsWriteDrainOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (targetInfo.getISAFamily() != triton::amdgpu::ISAFamily::CDNA5) {
      rewriter.eraseOp(op);
      return success();
    }
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getBuffer(),
        typeConverter->convertType(op.getBuffer().getType().getElementType()),
        rewriter);
    auto bufferTy = op.getBuffer().getType();
    auto bases = smemObj.getBases();
    int64_t elemsPerBase = product(bufferTy.getShape());
    auto encoding = bufferTy.getEncoding();
    if (auto part = dyn_cast<ttg::PartitionedSharedEncodingAttr>(encoding)) {
      auto allocShape = ttg::getShapePerCTA(
          part, ttg::dropPipeliningDim(bufferTy.getAllocShape(), part));
      auto viewShape = ttg::getShapePerCTA(
          part, ttg::dropPipeliningDim(bufferTy.getShape(), part));
      unsigned dim = part.getPartitionDim();
      int64_t pieceSize = allocShape[dim] / part.getNumLogicalPieces();
      // Subslice lowering rotates the bases so the first is the view's origin.
      bases = bases.take_front(std::min<int64_t>(
          bases.size(), llvm::divideCeil(viewShape[dim], pieceSize)));
      elemsPerBase = product(viewShape) / bases.size();
    }

    int64_t dwords = std::clamp<int64_t>(
        elemsPerBase * bufferTy.getElementType().getIntOrFloatBitWidth() / 32,
        1, ttg::lookupThreadsPerWarp(rewriter));
    Value lane = b.urem(getLaneId(rewriter, loc), b.i32_val(dwords));
    // Do not rely on an atomic to one LDS partition to make writes to another
    // partition visible to TDM.
    for (Value base : bases) {
      Value ptr = b.gep(base.getType(), i32_ty, base, lane);
      LLVM::AtomicRMWOp::create(rewriter, loc, LLVM::AtomicBinOp::_or, ptr,
                                b.i32_val(0), LLVM::AtomicOrdering::monotonic,
                                "workgroup", /*alignment=*/4,
                                /*isVolatile=*/true);
    }
    triton::amdgpu::MemoryCounterWaitOp::create(rewriter, loc, nullptr, nullptr,
                                                rewriter.getI32IntegerAttr(0));
    rewriter.eraseOp(op);
    return success();
  }

private:
  const mlir::triton::AMD::TargetInfo &targetInfo;
};

} // namespace

namespace mlir::triton::AMD {
void populateBarrierOpToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                     const TargetInfo &targetInfo,
                                     RewritePatternSet &patterns,
                                     ModuleAxisInfoAnalysis &axisInfoAnalysis,
                                     PatternBenefit benefit) {
  patterns.add<InitBarrierOpConversion>(typeConverter, benefit);
  patterns.add<ArriveBarrierOpConversion>(typeConverter, benefit);
  patterns.add<ReadBarrierPhaseOpConversion>(typeConverter, benefit);
  patterns.add<LdsWriteDrainOpConversion>(typeConverter, targetInfo, benefit);
}
} // namespace mlir::triton::AMD
