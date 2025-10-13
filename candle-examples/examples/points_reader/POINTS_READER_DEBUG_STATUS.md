# POINTS-Reader OCR Debugging - Status Report

## Executive Summary

POINTS-Reader implementation in Candle is encountering critical issues with attention masking that prevent proper OCR text extraction. The model outputs EOS tokens immediately or echoes the system message instead of extracting text from images.

---

## 🔍 Root Cause Analysis

### Primary Issue: Attention Mask Incompatibility

The fundamental problem is that vision tokens require **bidirectional attention** while text tokens need **causal masking**. This mixed attention pattern is not properly supported in the current Candle implementation.

#### What's Happening:
1. Default Qwen2 forward pass uses causal masking for ALL tokens
2. Vision tokens get masked incorrectly, preventing them from attending to each other
3. Model can't "see" the image properly, defaults to echoing text or stopping

#### Why PyTorch Works:
- PyTorch POINTS-Reader uses custom attention masks
- Vision tokens (image_pad positions) get bidirectional attention
- Text tokens maintain causal masking
- This mixed pattern enables proper vision-language understanding

---

## 🐛 Bugs Identified & Fix Attempts

### Bug #17: Missing Attention Mask ✅ IDENTIFIED
- **Issue**: `forward_embeds_all()` passes `None` for attention_mask
- **Location**: qwen2.rs:433
- **Status**: Root cause identified

### Bug #18: Candle where_cond Unsupported ❌ BLOCKED
- **Issue**: "Metal where_cond F32 BF16 not implemented"
- **Attempted Fix**: Create custom attention mask with where_cond
- **Result**: Candle doesn't support this operation on Metal

### Bug #19: Custom Attention Masks Hang ❌ BLOCKED
- **Issue**: All arithmetic mask operations cause execution hangs
- **Attempted Fixes**:
  - `(1 - mask) * NEG_INF` - hangs
  - `mask.affine(-1e9, 0.0)` - hangs
  - Direct tensor operations - all hang
- **Result**: Cannot create custom masks with current Candle

### Bug #20: Generation Config Mismatch ✅ FIXED
- **Issue**: temperature=0.0, should be 1.0
- **Fix**: Updated main.rs generation config
- **Result**: Now matches official config

### Bug #21: System Message Echo 🔧 WORKAROUND
- **Issue**: Model outputs system message instead of OCR
- **Workaround**: Removed system message from prompt
- **Result**: Reduces echoing but doesn't fix core issue

### Bug #22: Token Filtering 🔧 ATTEMPTED
- **Issue**: Model generates forbidden tokens
- **Fix**: Added forbidden token filtering
- **Result**: Prevents some bad outputs but doesn't enable OCR

### Bug #23: Mixed Attention Mask ❌ MEMORY ISSUES
- **Issue**: Need mixed causal/bidirectional masking
- **Fix**: Created `prepare_mixed_attention_mask()`
- **Result**: Creates 1114x1114 tensor, causes memory issues

### Bug #24: No-Mask Approach 🔄 IN PROGRESS
- **Issue**: Simplify by disabling all masking when vision present
- **Fix**: Added `forward_embeds_no_mask()`
- **Result**: Still testing, may cause timeouts

---

## 📊 Technical Details

### Vision Token Flow
```
1. Image → NaViT encoder → 1073 vision features
2. Vision projector → 256 merged features (after 2x2 spatial merge)
3. Replace <|image_pad|> tokens with vision features
4. Forward through Qwen2.5 LLM
```

### Token Structure Example
```
Positions 0-3:    <|im_start|>user\n<|vision_start|>  [CAUSAL]
Positions 4-259:  <|image_pad|> x 256                 [NEEDS BIDIRECTIONAL]
Positions 260+:   <|vision_end|>Extract text...       [CAUSAL]
```

### Attention Requirements
- **Vision tokens (4-259)**: Must see ALL other vision tokens (bidirectional)
- **Text before vision**: Standard causal masking
- **Text after vision**: Can attend to vision + past text (causal)

---

## 🚧 Current Blockers

1. **Candle Framework Limitations**:
   - No `where_cond` support for Metal
   - Arithmetic operations on masks cause hangs
   - Large tensor operations (1114x1114) cause memory issues

2. **Architecture Constraints**:
   - Qwen2 layers expect either full causal or no masking
   - No built-in support for mixed attention patterns
   - Cannot efficiently create custom masks

3. **Performance Issues**:
   - Full attention masks too memory intensive
   - Simplified approaches cause execution timeouts
   - Metal backend limitations on tensor operations

---

## 💡 Potential Solutions

### Option 1: Patch Candle Framework
- Implement `where_cond` for Metal backend
- Fix arithmetic operations hanging issue
- Add native mixed attention mask support

### Option 2: Modify Architecture
- Create custom attention layer for vision-language
- Bypass standard Qwen2 attention mechanism
- Implement specialized vision-aware forward pass

### Option 3: Two-Pass Approach
- Process vision tokens separately without masking
- Process text with standard causal masking
- Merge hidden states after attention

### Option 4: Chunked Processing
- Break large sequences into smaller chunks
- Apply appropriate masking per chunk
- Reassemble for final output

---

## 📝 Next Steps

1. **Immediate**: Test no-mask approach with smaller sequences
2. **Short-term**: Investigate two-pass processing approach
3. **Long-term**: Contribute mixed attention support to Candle

---

## 🔗 References

- Original POINTS-Reader: https://github.com/TencentYoutuResearch/POINTS
- Qwen2-VL Architecture: https://github.com/QwenLM/Qwen2-VL
- Candle Framework: https://github.com/huggingface/candle

---

## Session History

- **Session #10**: Initial bug discovery, vision pipeline validation
- **Session #11**: Attention mask investigation, multiple fix attempts
- **Current Status**: Testing simplified no-masking approach

---

*Last Updated: 2025-10-13*
*Status: BLOCKED - Awaiting Candle framework improvements or architectural workaround*