from lm05b.tools.profile_step import bucket


def test_profile_buckets_attention_before_gdn():
    # FA2's kernel names contain "fla" (flash); they were counted as GDN before the attention check came first
    assert bucket("void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<256, 128, 64, 8>>") == "attention"
    assert bucket("void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<...>") == "attention"
    assert bucket("fmha_cutlassB_bf16_aligned_128x64_k65536_sm80(PyTorchMemEffAttention::AttentionBackwardKernel)") == "attention"
    assert bucket("triton_tem_fused_zeros_1") == "attention"           # FlexAttention's backward template
    assert bucket("triton_tem_fused_mm_3") == "matmul"                 # a max-autotune matmul template is not
    assert bucket("chunk_gated_delta_rule_bwd_kernel_wy_dqkg") == "gdn (fla)"
    assert bucket("l2norm_bwd_kernel") == "gdn (fla)"
    assert bucket("causal_conv1d_bwd_kernel") == "short conv (fla)"
    assert bucket("ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_nt") == "matmul"
    assert bucket("triton_poi_fused__to_copy_add_constant_pad_nd_mul_slice_backward_8") == "triton (inductor fused)"
    assert bucket("void at::native::elementwise_kernel<128, 4>") == "other"
