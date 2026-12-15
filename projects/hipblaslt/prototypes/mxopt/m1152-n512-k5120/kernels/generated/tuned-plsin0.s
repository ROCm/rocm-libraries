
/******************************************/
/* Begin Kernel                           */
/******************************************/
.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.protected Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT64x32x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT4_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB1_WS64_WG16_4_1_WGMXCC1
.globl Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT64x32x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT4_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB1_WS64_WG16_4_1_WGMXCC1
.p2align 8
.type Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT64x32x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT4_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB1_WS64_WG16_4_1_WGMXCC1,@function
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT64x32x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT4_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB1_WS64_WG16_4_1_WGMXCC1
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_accum_offset 136 // accvgpr offset
  .amdhsa_next_free_vgpr 168 // vgprs
  .amdhsa_next_free_sgpr 84 // sgprs
  .amdhsa_group_segment_fixed_size 53248 // lds bytes
  .amdhsa_private_segment_fixed_size 0
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 1
  .amdhsa_system_sgpr_workgroup_id_z 1
  .amdhsa_system_vgpr_workitem_id 0
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_user_sgpr_count 13
  .amdhsa_user_sgpr_kernarg_preload_length 11
  .amdhsa_user_sgpr_kernarg_preload_offset 0
.end_amdhsa_kernel
.text
/* Num VGPR   =131 */
/* Num AccVGPR=32 */
/* Num SGPR   =84 */

/******************************************/
/* Optimizations and Config:              */
/******************************************/
/* ThreadTile= 16 x 2 */
/* SubGroup= 4 x 16 */
/* VectorWidthA=1 */
/* VectorWidthB=1 */
/* GlobalReadVectorWidthA=16, GlobalReadVectorWidthB=16 */
/* DirectToLdsA=True */
/* DirectToLdsB=True */
/* UseSgprForGRO=False */
.amdgpu_metadata
---
custom.config:
  InternalSupportParams:
    KernArgsVersion: 3
amdhsa.version:
  - 1
  - 1
amdhsa.kernels:
  - .name: Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT64x32x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT4_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB1_WS64_WG16_4_1_WGMXCC1
    .symbol: 'Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT64x32x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT4_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB1_WS64_WG16_4_1_WGMXCC1.kd'
    .language:                   OpenCL C
    .language_version:
      - 2
      - 0
    .args:
      - .name:            Gemm info
        .size:            4
        .offset:          0
        .value_kind:      by_value
        .value_type:      u32
      - .name:            kernel info0
        .size:            4
        .offset:          4
        .value_kind:      by_value
        .value_type:      u32
      - .name:            kernel info1
        .size:            4
        .offset:          8
        .value_kind:      by_value
        .value_type:      u32
      - .name:            numWG
        .size:            4
        .offset:          12
        .value_kind:      by_value
        .value_type:      u32
      - .name:            SizesFree0
        .size:            4
        .offset:          16
        .value_kind:      by_value
        .value_type:      u32
      - .name:            SizesFree1
        .size:            4
        .offset:          20
        .value_kind:      by_value
        .value_type:      u32
      - .name:            SizesFree2
        .size:            4
        .offset:          24
        .value_kind:      by_value
        .value_type:      u32
      - .name:            SizesSum0
        .size:            4
        .offset:          28
        .value_kind:      by_value
        .value_type:      u32
      - .name:            A
        .size:            8
        .offset:          32
        .value_kind:      global_buffer
        .value_type:      fp8
        .address_space:   generic
      - .name:            MXSA
        .size:            8
        .offset:          40
        .value_kind:      global_buffer
        .value_type:      void
        .address_space:   generic
      - .name:            B
        .size:            8
        .offset:          48
        .value_kind:      global_buffer
        .value_type:      fp8
        .address_space:   generic
      - .name:            MXSB
        .size:            8
        .offset:          56
        .value_kind:      global_buffer
        .value_type:      void
        .address_space:   generic
      - .name:            strideA0
        .size:            4
        .offset:          64
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideA1
        .size:            4
        .offset:          68
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideMXSA0
        .size:            4
        .offset:          72
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideMXSA1
        .size:            4
        .offset:          76
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideB0
        .size:            4
        .offset:          80
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideB1
        .size:            4
        .offset:          84
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideMXSB0
        .size:            4
        .offset:          88
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideMXSB1
        .size:            4
        .offset:          92
        .value_kind:      by_value
        .value_type:      u32
      - .name:            alpha
        .size:            4
        .offset:          96
        .value_kind:      by_value
        .value_type:      f32
      - .name:            beta
        .size:            4
        .offset:          100
        .value_kind:      by_value
        .value_type:      f32
      - .name:            D
        .size:            8
        .offset:          104
        .value_kind:      global_buffer
        .value_type:      bf16
        .address_space:   generic
      - .name:            C
        .size:            8
        .offset:          112
        .value_kind:      global_buffer
        .value_type:      bf16
        .address_space:   generic
      - .name:            strideD0
        .size:            4
        .offset:          120
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideD1
        .size:            4
        .offset:          124
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideC0
        .size:            4
        .offset:          128
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideC1
        .size:            4
        .offset:          132
        .value_kind:      by_value
        .value_type:      u32
      - .name:            AddressScaleA
        .size:            8
        .offset:          136
        .value_kind:      global_buffer
        .value_type:      f32
        .address_space:   generic
      - .name:            AddressScaleB
        .size:            8
        .offset:          144
        .value_kind:      global_buffer
        .value_type:      f32
        .address_space:   generic
      - .name:            AddressScaleAlphaVec
        .size:            8
        .offset:          152
        .value_kind:      global_buffer
        .value_type:      f32
        .address_space:   generic
      - .name:            bias
        .size:            8
        .offset:          160
        .value_kind:      global_buffer
        .value_type:      void
        .address_space:   generic
      - .name:            biasType
        .size:            4
        .offset:          168
        .value_kind:      by_value
        .value_type:      u32
      - .name:            StrideBias
        .size:            4
        .offset:          172
        .value_kind:      by_value
        .value_type:      u32
      - .name:            batchOffsetD
        .size:            8
        .offset:          176
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetC
        .size:            8
        .offset:          184
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetA
        .size:            8
        .offset:          192
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetB
        .size:            8
        .offset:          200
        .value_kind:      by_value
        .value_type:      u64
    .group_segment_fixed_size:   53248
    .kernarg_segment_align:      8
    .kernarg_segment_size:       208
    .max_flat_workgroup_size:    64
    .private_segment_fixed_size: 0
    .sgpr_count:                 84
    .sgpr_spill_count:           0
    .vgpr_count:                 131
    .vgpr_spill_count:           0
    .wavefront_size:             64
...
.end_amdgpu_metadata
Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT64x32x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT4_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB1_WS64_WG16_4_1_WGMXCC1:
label_ASM_Start:  /// Main body of the asm kernel
.macro V_MAGIC_DIV vgprDstIdx:req, dividend:req, magicNumber:req, magicShift:req, magicA:req
    v_mul_hi_u32 v[\vgprDstIdx+1], \dividend, \magicNumber
    v_mul_lo_u32 v[\vgprDstIdx+0], \dividend, \magicA
    v_add_u32 v[\vgprDstIdx+0], v[\vgprDstIdx+0], v[\vgprDstIdx+1]
    v_lshrrev_b32 v[\vgprDstIdx+0], \magicShift, v[\vgprDstIdx+0]
.endm
.set vgprSerial, 0

/******************************************/
/* SGPR Assignments                       */
/******************************************/
.set sgprKernArgAddress, 0
.set sgprWorkGroup0, 2
.set sgprWorkGroup1, 3
.set sgprWorkGroup2, 4
.set sgprArgType, 5
.set sgprGSUSumIdx, 6
.set sgprGSULog2BpeC, 8
.set sgprGSULog2BpeD, 9
.set sgprStaggerU, 10
.set sgprWGM, 11
.set sgprLoopCounterL, 12
.set sgprOrigLoopCounter, 13
.set sgprNumWorkGroups0, 14
.set sgprNumWorkGroups1, 15
.set sgprSizesFree, 16
.set sgprSizesSum, 19
.set sgprAddressA, 20
.set sgprAddressMXSA, 22
.set sgprAddressB, 24
.set sgprAddressMXSB, 26
.set sgprStridesA, 28
.set sgprStridesMXSA, 30
.set sgprStridesB, 32
.set sgprStridesMXSB, 34
.set sgprAlpha, 36
.set sgprBeta, 37
.set sgprAddressD, 38
.set sgprAddressC, 40
.set sgprStridesD, 42
.set sgprStridesC, 44
.set sgprGSU, 46
.set sgprSwapMXSB, 47
.set sgprSwapMXSA, 48
.set sgprSwapB, 49
.set sgprSwapA, 50
.set sgprLocalWriteBaseAddrMXSB, 51
.set sgprLocalWriteBaseAddrMXSA, 52
.set sgprLocalWriteBaseAddrB, 53
.set sgprLocalWriteBaseAddrA, 54

/* MX scale group span (Strides<tc> renamed after the prologue rewrites it) */
.set sgprScaleGroupSpanMXSA, sgprStridesMXSA+0
.set sgprScaleGroupSpanMXSB, sgprStridesMXSB+0

/* Size Assignments */
.set sgprSizeI, sgprSizesFree+0
.set sgprSizeJ, sgprSizesFree+1
.set sgprSizeK, sgprSizesFree+2
.set sgprSizeL, sgprSizesSum+0

/* Stride Assignments */
.set constStrideD0I, 1
.set sgprStrideD1J, sgprStridesD+0
.set sgprStrideDK, sgprStridesD+1
.set constStrideC0I, 1
.set sgprStrideC1J, sgprStridesC+0
.set sgprStrideCK, sgprStridesC+1
.set constStrideAL, 1
.set sgprStrideA0I, sgprStridesA+0
.set sgprStrideAK, sgprStridesA+1
.set constStrideBL, 1
.set sgprStrideB1J, sgprStridesB+0
.set sgprStrideBK, sgprStridesB+1
.set constStrideMXSAL, 1
.set sgprStrideMXSA0I, sgprStridesMXSA+0
.set sgprStrideMXSAK, sgprStridesMXSA+1
.set constStrideMXSBL, 1
.set sgprStrideMXSB1J, sgprStridesMXSB+0
.set sgprStrideMXSBK, sgprStridesMXSB+1

.set MT0, 64
.set MT1, 32
.set DepthU, 256
/* Number of elements to shift-left SRD */
.set SrdShiftLeftA, 0
.set SrdShiftLeftMXSA, 16
.set SrdShiftLeftB, 0
.set SrdShiftLeftMXSB, 16
/* 2GB limit - set offsets to -1 to exceed this and clamp */
.set BufferLimit, 0xffffffff
.set BufferOOB, 0xfffff000

/******************************************/
/* Bits 127:96 of SRD.                    */
/* hex: 0x20000                           */
/* dst_sel_x (3b): 0                      */
/* dst_sel_y (3b): 0                      */
/* dst_sel_z (3b): 0                      */
/* dst_sel_w (3b): 0                      */
/* num_format (3b): 0                     */
/* data_format (4b): 4                    */
/* user_vm_enable (1b): 0                 */
/* user_vm_mode (1b): 0                   */
/* index_stride (2b): 0                   */
/* add_tid_enable (1b): 0                 */
/* _unusedA (3b): 0                       */
/* nv (1b): 0                             */
/* _unusedB (2b): 0                       */
/* type (2b): 0                           */
/******************************************/
.set Srd127_96, 0x20000
/* 2 LDS Blocks for PGR 2 */
.set LdsOneBlockSize, 25344
.set LdsBlockEndSize, 50688

/******************************************/
/* Allocate Resources                     */
/******************************************/

/* Load num of Gemms */
s_load_dword s55, s[sgprKernArgAddress:sgprKernArgAddress+1], 0

/* Load packed kernel args (StaggerU/GSU) */
s_load_dword s57, s[sgprKernArgAddress:sgprKernArgAddress+1], 4

/* Load WGM data */
s_load_dword s[sgprWGM], s[sgprKernArgAddress:sgprKernArgAddress+1], 8

/* Load num of WGs */
s_load_dword s58, s[sgprKernArgAddress:sgprKernArgAddress+1], 12
s_waitcnt lgkmcnt(0)                               // load args
s_lshr_b32 s56, s55, 0x1e                          // Get arg type
s_and_b32 s55, 0x3fffffff, s55                     // Get nums of gemm
s_cmp_eq_u32 s56, 3                                // Is kernel argType == 3
s_cbranch_scc1 label_Bypass_ArgType3_to_ArgType0_Instance1
s_cmp_eq_u32 s56, 0                                // Is kernel args
s_cbranch_scc0 label_HBMArgs
label_Bypass_ArgType3_to_ArgType0_Instance1:
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], 0x10 // Shift common args
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0

/* Load Kernel Args */
s_load_dwordx16 s[16:31], s[sgprKernArgAddress:sgprKernArgAddress+1], 0 // 0
s_load_dwordx8 s[32:39], s[sgprKernArgAddress:sgprKernArgAddress+1], 64 // 64
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 96 // 96
s_load_dwordx2 s[44:45], s[sgprKernArgAddress:sgprKernArgAddress+1], 112 // 112
s_waitcnt lgkmcnt(0)                               // preload
s_branch label_LoadArgsEnd
label_HBMArgs:

/* Load address of kernel arguments */
s_load_dwordx2 s[sgprKernArgAddress:sgprKernArgAddress+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 16
s_waitcnt lgkmcnt(0)                               // wait for args to load
label_LoadArgsEnd:
s_branch label_common_kernel_entry

/* pad 33 snops to satisfy 0x100 code size for Preload Backward Compatibility Prologue */
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
label_Preload_Offset_Start:
s_and_b32 s55, 0x3fffffff, s2                      // Get nums of gemm
s_lshr_b32 s56, s2, 0x1e                           // Get arg type
s_mov_b32 s57, s3                                  // Preload internal args
s_cmp_eq_u32 s56, 3                                // Is kernel argType == 3
s_cbranch_scc1 label_Bypass_ArgType3_to_ArgType0_Instance2
s_cmp_eq_u32 s56, 0                                // Is kernel args
s_cbranch_scc0 label_Preload_HBMArgs
label_Bypass_ArgType3_to_ArgType0_Instance2:
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], 0x10 // Shift common args
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0

/* Load Kernel Args */
s_load_dword s23, s[sgprKernArgAddress:sgprKernArgAddress+1], 28 // 28
s_load_dwordx16 s[24:39], s[sgprKernArgAddress:sgprKernArgAddress+1], 32 // 32
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 96 // 96
s_load_dwordx2 s[44:45], s[sgprKernArgAddress:sgprKernArgAddress+1], 112 // 112
s_mov_b64 s[16:17], s[6:7]                         // move preload data to correct sgpr
s_mov_b64 s[18:19], s[8:9]                         // move preload data to correct sgpr
s_mov_b64 s[20:21], s[10:11]                       // move preload data to correct sgpr
s_mov_b32 s22, s12                                 // move preload data to correct sgpr
s_branch label_Preload_LoadArgsEnd
label_Preload_HBMArgs:
s_mov_b64 s[sgprKernArgAddress:sgprKernArgAddress+1], s[6:7] // Load address of kernel arguments
label_Preload_LoadArgsEnd:
s_mov_b32 s[sgprWGM], s4                           // Preload internal args2
s_mov_b32 s58, s5                                  // Load num of WGs
label_common_kernel_entry:  /// for both preload/non-preload common code
s_mov_b32 s[sgprWorkGroup0+0], s13                 // restore workgroup id
s_mov_b32 s[sgprWorkGroup0+1], s14                 // restore workgroup id
s_mov_b32 s[sgprWorkGroup0+2], s15                 // restore workgroup id
s_and_b32 s[sgprStaggerU], s57, 0xffff0000         // Restore StaggerU related vars
s_lshr_b32 s[sgprStaggerU], s[sgprStaggerU], 0x10
s_and_b32 s[sgprGSU], s57, 0xffff                  // Restore GSUConfig and GSU
s_mov_b32 s[sgprArgType], s56
s_mov_b32 m0, 0xd000                               // LDS clamp at 53248 bytes
v_mov_b32 v[vgprSerial], v0                        // thread serial id

/* remap workgroup to XCCs */
s_lshr_b32 s64, s[sgprWGM], 0x10                   // Get WGMXCC
s_ff1_i32_b32 s64, s64                             // Get log(WGMXCC)
s_lshr_b32 s65, s[sgprWGM], 0x16                   // Get CU_Count
/* remap WGs if WGMXCC > 1 ( log(WGMXCC) > 0 ) */
s_cmp_gt_i32 s64, 0
s_cbranch_scc0 label_skip_WGMXCC
/* only remap WGs in the range */
s_lshr_b32 s61, s58, s64
s_lshl_b32 s61, s61, s64
s_cmp_ge_u32 s[sgprWorkGroup0], s61
s_cbranch_scc1 label_skip_WGMXCC
s_cmp_eq_u32 s65, 0                                // CU_Count == 0 ?
s_cbranch_scc0 label_XCCG_nonzero
s_lshr_b32 s61, s[sgprWorkGroup0], s64
s_bfm_b32 s62, s64, 0
s_and_b32 s62, s[sgprWorkGroup0], s62
s_lshr_b32 s63, s58, s64
s_mul_i32 s62, s62, s63
s_add_u32 s[sgprWorkGroup0], s61, s62
s_branch label_skip_WGMXCC
label_XCCG_nonzero:
/* temp0 = (wg//CU_Count)*CU_Count */
v_cvt_f64_u32 v[2:3], s65                          // s61 = s[sgprWorkGroup0] / s65
v_rcp_f64 v[2:3], v[2:3]                           // s61 = s[sgprWorkGroup0] / s65
v_cvt_f64_u32 v[4:5], s[sgprWorkGroup0]            // s61 = s[sgprWorkGroup0] / s65
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s61 = s[sgprWorkGroup0] / s65
v_cvt_u32_f64 v2, v[2:3]                           // s61 = s[sgprWorkGroup0] / s65
v_mul_lo_u32 v3, v2, s65                           // s61 = s[sgprWorkGroup0] / s65
v_sub_u32 v4, s[sgprWorkGroup0], v3                // s61 = s[sgprWorkGroup0] / s65
v_cmpx_ge_u32 exec, v4, s65                        // s61 = s[sgprWorkGroup0] / s65
v_add_u32 v2, v2, 1                                // s61 = s[sgprWorkGroup0] / s65
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v3, v2, s65                           // s61 = s[sgprWorkGroup0] / s65
v_sub_u32 v4, s[sgprWorkGroup0], v3                // s61 = s[sgprWorkGroup0] / s65
v_readfirstlane_b32 s61, v2                        // quotient
v_readfirstlane_b32 s62, v4                        // remainder
s_mul_i32 s61, s61, s65
/* temp1 = (wg%CU_Count)//WGMXCC */
s_lshr_b32 s62, s62, s64
/* temp0 = temp0 + temp1 */
s_add_u32 s61, s61, s62
/* temp1 = (wg%WGMXCC) * ((WGs - (WGs//CU_Count) * CU_Count) if (wg > (WGs//CU_Count) * CU_Count) else CU_Count)//WGMXCC */
v_cvt_f64_u32 v[2:3], s65                          // s62 = s58 / s65
v_rcp_f64 v[2:3], v[2:3]                           // s62 = s58 / s65
v_cvt_f64_u32 v[4:5], s58                          // s62 = s58 / s65
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s62 = s58 / s65
v_cvt_u32_f64 v2, v[2:3]                           // s62 = s58 / s65
v_mul_lo_u32 v3, v2, s65                           // s62 = s58 / s65
v_sub_u32 v4, s58, v3                              // s62 = s58 / s65
v_cmpx_ge_u32 exec, v4, s65                        // s62 = s58 / s65
v_add_u32 v2, v2, 1                                // s62 = s58 / s65
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s62, v2                        // quotient
s_mul_i32 s62, s62, s65
s_sub_u32 s63, s58, s62
s_cmp_gt_u32 s[sgprWorkGroup0], s62
s_cselect_b32 s62, s63, s65
s_lshr_b32 s62, s62, s64
s_bfm_b32 s63, s64, 0
s_and_b32 s63, s[sgprWorkGroup0], s63
s_mul_i32 s62, s62, s63
/* WorkGroup0 = temp0 + temp1 */
s_add_u32 s[sgprWorkGroup0], s61, s62
label_skip_WGMXCC:  /// skip WGMXCC if no enough WGs to remap
s_cmp_eq_u32 s56, 3
s_cbranch_scc1 label_ArgType3_Routed_To_ArgType0
s_cmp_eq_u32 s56, 0
s_cbranch_scc0 label_MultiGemm
label_ArgType3_Routed_To_ArgType0:
s_lshr_b32 s[sgprNumWorkGroups0], s[sgprSizesFree+0], 6 // s[sgprNumWorkGroups0] = s[sgprSizesFree+0] / 64
s_and_b32 s57, 63, s[sgprSizesFree+0]              // s57 = s[sgprSizesFree+0] % 64
s_cmp_gt_u32 s57, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups0], s[sgprNumWorkGroups0], 0 // Increment if remainder > 0
s_lshr_b32 s[sgprNumWorkGroups1], s[sgprSizesFree+1], 5 // s[sgprNumWorkGroups1] = s[sgprSizesFree+1] / 32
s_and_b32 s57, 31, s[sgprSizesFree+1]              // s57 = s[sgprSizesFree+1] % 32
s_cmp_gt_u32 s57, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups1], s[sgprNumWorkGroups1], 0 // Increment if remainder > 0
s_waitcnt lgkmcnt(0)                               // wait for 92/0 bytes of kern args over preload

/* remap wg from 1D(idxWG012) to 3D(wg2,wg1,wg0) */
/* wg2 = idxWG012 * smallMagicNumber(1/(numWG0*numWG1)) */
s_mul_i32 s56, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1]
s_and_b32 s57, s[sgprGSU], 0xfff                   // Restore GSU
s_mul_i32 s56, s56, s57
v_cvt_f32_u32 v1, s56                              // s56 = s[sgprWorkGroup0] / s56
v_rcp_iflag_f32 v1, v1                             // s56 = s[sgprWorkGroup0] / s56
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s56 = s[sgprWorkGroup0] / s56
v_mul_lo_u32 v2, v1, s56                           // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprWorkGroup0], v1             // s56 = s[sgprWorkGroup0] / s56
v_mul_lo_u32 v2, v1, s56                           // s56 = s[sgprWorkGroup0] / s56
v_sub_u32 v2, s[sgprWorkGroup0], v2                // s56 = s[sgprWorkGroup0] / s56
v_cmpx_ge_u32 exec, v2, s56                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s56                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s56                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s56                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s56, v1                        // quotient
s_mov_b32 s[sgprWorkGroup2], s56
/* idxWG01 = idxWG012 - wg2 * numWG0 * numWG1 */
s_mul_i32 s56, s[sgprNumWorkGroups1], s[sgprNumWorkGroups0]
s_mul_i32 s56, s56, s[sgprWorkGroup2]
s_mul_i32 s56, s56, s57
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s56
/* wg1 = idxWG01 * smallMagicNumber(1/numWG0) */
v_cvt_f32_u32 v1, s[sgprNumWorkGroups0]            // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_rcp_iflag_f32 v1, v1                             // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups0]         // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprWorkGroup0], v1             // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups0]         // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_sub_u32 v2, s[sgprWorkGroup0], v2                // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s56, v1                        // quotient
s_mov_b32 s[sgprWorkGroup1], s56
/* wg0 = idxWG01 - wg1 * numWG0 */
s_mul_i32 s56, s[sgprWorkGroup1], s[sgprNumWorkGroups0]
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s56
s_branch label_MultiGemmEnd
label_MultiGemm:

/* Check if custom structure pointer is null */
s_and_b32 s64, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s64, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_IsExternalValid               // branch if ArgType == 2
s_mov_b32 s15, 160                                 // KernArgAddressOffset
s_mul_i32 s62, s55, 4
s_mov_b64 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1]
s_branch label_IsExternalValidEnd
label_IsExternalValid:
s_mov_b32 s15, 260
s_mov_b32 s62, 0
s_mov_b64 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1]
label_IsExternalValidEnd:
s_cmpk_eq_u32 s55, 1                               // if gemm_count is 1?
s_cbranch_scc1 label_GG_WaveSearch_OneGemm         // one gemm: the scalar path below

/* Grouped Gemm:: wave-parallel search, 64 gemms per chunk, 6 chunks per load */
s_waitcnt lgkmcnt(0)
v_and_b32 v28, 63, v[vgprSerial]                   // lane id
s_mov_b32 s14, 0                                   // first gemm of the load
s_mov_b32 s63, 0                                   // tiles before the chunk
label_GG_WaveSearch_Loop:
v_add_u32 v29, s14, v28                            // gemm index
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[58:59]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s62, v29                            // + offset of the first gemm
global_load_dwordx4 v[4:7], v29, s[56:57]          // chunk 0: load M, N, B, K
s_add_u32 s60, s14, 64
s_cmp_ge_u32 s60, s55                              // chunk 1 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 64, v29
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[58:59]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s62, v29                            // + offset of the first gemm
global_load_dwordx4 v[8:11], v29, s[56:57]         // chunk 1: load M, N, B, K
s_add_u32 s60, s14, 128
s_cmp_ge_u32 s60, s55                              // chunk 2 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 128, v29
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[58:59]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s62, v29                            // + offset of the first gemm
global_load_dwordx4 v[12:15], v29, s[56:57]        // chunk 2: load M, N, B, K
s_add_u32 s60, s14, 192
s_cmp_ge_u32 s60, s55                              // chunk 3 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 192, v29
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[58:59]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s62, v29                            // + offset of the first gemm
global_load_dwordx4 v[16:19], v29, s[56:57]        // chunk 3: load M, N, B, K
s_add_u32 s60, s14, 256
s_cmp_ge_u32 s60, s55                              // chunk 4 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 256, v29
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[58:59]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s62, v29                            // + offset of the first gemm
global_load_dwordx4 v[20:23], v29, s[56:57]        // chunk 4: load M, N, B, K
s_add_u32 s60, s14, 320
s_cmp_ge_u32 s60, s55                              // chunk 5 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 320, v29
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[58:59]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s62, v29                            // + offset of the first gemm
global_load_dwordx4 v[24:27], v29, s[56:57]        // chunk 5: load M, N, B, K
label_GG_WaveSearch_LoadsDone:
s_waitcnt vmcnt(0)
/* chunk 0 */
v_add_u32 v29, s14, v28                            // gemm index
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_lshrrev_b32 v30, 6, v4
v_and_b32 v32, 63, v4
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v5
v_and_b32 v29, 31, v5
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v6                          // * batch
s_and_b32 s60, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s60                         // * GSU
v_cndmask_b32 v30, 0, v30, s[58:59]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v31, v30
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:1 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:2 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:4 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:8 bound_ctrl:0
v_add_u32 v31, v31, v32
s_nop 1
v_readlane_b32 s16, v31, 15                        // row 0 total
v_readlane_b32 s17, v31, 31                        // row 1 total
v_readlane_b32 s18, v31, 47                        // row 2 total
v_readlane_b32 s19, v31, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s63
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s63                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[58:59], 15, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[58:59], 31, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[58:59], 47, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[58:59], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s60, s58, s59
s_cbranch_scc1 label_GG_WaveSearch_Hit0
s_mov_b32 s63, s19
s_add_u32 s60, s14, 64
s_cmp_ge_u32 s60, s55                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last0
/* chunk 1 */
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 64, v29
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_lshrrev_b32 v30, 6, v8
v_and_b32 v32, 63, v8
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v9
v_and_b32 v29, 31, v9
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v10                         // * batch
s_and_b32 s60, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s60                         // * GSU
v_cndmask_b32 v30, 0, v30, s[58:59]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v31, v30
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:1 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:2 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:4 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:8 bound_ctrl:0
v_add_u32 v31, v31, v32
s_nop 1
v_readlane_b32 s16, v31, 15                        // row 0 total
v_readlane_b32 s17, v31, 31                        // row 1 total
v_readlane_b32 s18, v31, 47                        // row 2 total
v_readlane_b32 s19, v31, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s63
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s63                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[58:59], 15, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[58:59], 31, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[58:59], 47, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[58:59], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s60, s58, s59
s_cbranch_scc1 label_GG_WaveSearch_Hit1
s_mov_b32 s63, s19
s_add_u32 s60, s14, 128
s_cmp_ge_u32 s60, s55                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last1
/* chunk 2 */
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 128, v29
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_lshrrev_b32 v30, 6, v12
v_and_b32 v32, 63, v12
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v13
v_and_b32 v29, 31, v13
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v14                         // * batch
s_and_b32 s60, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s60                         // * GSU
v_cndmask_b32 v30, 0, v30, s[58:59]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v31, v30
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:1 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:2 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:4 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:8 bound_ctrl:0
v_add_u32 v31, v31, v32
s_nop 1
v_readlane_b32 s16, v31, 15                        // row 0 total
v_readlane_b32 s17, v31, 31                        // row 1 total
v_readlane_b32 s18, v31, 47                        // row 2 total
v_readlane_b32 s19, v31, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s63
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s63                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[58:59], 15, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[58:59], 31, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[58:59], 47, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[58:59], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s60, s58, s59
s_cbranch_scc1 label_GG_WaveSearch_Hit2
s_mov_b32 s63, s19
s_add_u32 s60, s14, 192
s_cmp_ge_u32 s60, s55                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last2
/* chunk 3 */
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 192, v29
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_lshrrev_b32 v30, 6, v16
v_and_b32 v32, 63, v16
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v17
v_and_b32 v29, 31, v17
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v18                         // * batch
s_and_b32 s60, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s60                         // * GSU
v_cndmask_b32 v30, 0, v30, s[58:59]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v31, v30
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:1 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:2 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:4 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:8 bound_ctrl:0
v_add_u32 v31, v31, v32
s_nop 1
v_readlane_b32 s16, v31, 15                        // row 0 total
v_readlane_b32 s17, v31, 31                        // row 1 total
v_readlane_b32 s18, v31, 47                        // row 2 total
v_readlane_b32 s19, v31, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s63
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s63                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[58:59], 15, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[58:59], 31, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[58:59], 47, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[58:59], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s60, s58, s59
s_cbranch_scc1 label_GG_WaveSearch_Hit3
s_mov_b32 s63, s19
s_add_u32 s60, s14, 256
s_cmp_ge_u32 s60, s55                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last3
/* chunk 4 */
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 256, v29
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_lshrrev_b32 v30, 6, v20
v_and_b32 v32, 63, v20
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v21
v_and_b32 v29, 31, v21
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v22                         // * batch
s_and_b32 s60, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s60                         // * GSU
v_cndmask_b32 v30, 0, v30, s[58:59]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v31, v30
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:1 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:2 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:4 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:8 bound_ctrl:0
v_add_u32 v31, v31, v32
s_nop 1
v_readlane_b32 s16, v31, 15                        // row 0 total
v_readlane_b32 s17, v31, 31                        // row 1 total
v_readlane_b32 s18, v31, 47                        // row 2 total
v_readlane_b32 s19, v31, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s63
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s63                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[58:59], 15, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[58:59], 31, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[58:59], 47, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[58:59], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s60, s58, s59
s_cbranch_scc1 label_GG_WaveSearch_Hit4
s_mov_b32 s63, s19
s_add_u32 s60, s14, 320
s_cmp_ge_u32 s60, s55                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last4
/* chunk 5 */
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 320, v29
v_cmp_gt_u32 s[58:59], s55, v29                    // index < gemm count
v_lshrrev_b32 v30, 6, v24
v_and_b32 v32, 63, v24
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v25
v_and_b32 v29, 31, v25
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v26                         // * batch
s_and_b32 s60, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s60                         // * GSU
v_cndmask_b32 v30, 0, v30, s[58:59]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v31, v30
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:1 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:2 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:4 bound_ctrl:0
v_add_u32 v31, v31, v32
v_mov_b32 v32, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v32, v31 row_shr:8 bound_ctrl:0
v_add_u32 v31, v31, v32
s_nop 1
v_readlane_b32 s16, v31, 15                        // row 0 total
v_readlane_b32 s17, v31, 31                        // row 1 total
v_readlane_b32 s18, v31, 47                        // row 2 total
v_readlane_b32 s19, v31, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s63
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s63                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[58:59], 15, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[58:59], 31, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[58:59], 47, v28
v_cndmask_b32 v29, v29, v32, s[58:59]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[58:59], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s60, s58, s59
s_cbranch_scc1 label_GG_WaveSearch_Hit5
s_mov_b32 s63, s19
s_add_u32 s60, s14, 384
s_cmp_ge_u32 s60, s55                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last5
s_add_u32 s14, s14, 384
s_branch label_GG_WaveSearch_Loop
label_GG_WaveSearch_Last0:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit0:
s_ff1_i32_b32 s60, s59                             // ff1(cmp_hi)
s_add_u32 s60, s60, 32
s_ff1_i32_b32 s61, s58                             // ff1(cmp_lo)
s_cmp_eq_i32 s61, -1
s_cselect_b32 s61, s60, s61
label_GG_WaveSearch_Select0:
v_readlane_b32 s16, v4, s61
v_readlane_b32 s17, v5, s61
v_readlane_b32 s18, v6, s61
v_readlane_b32 s19, v7, s61
v_readlane_b32 s60, v30, s61                       // tiles of the gemm
v_readlane_b32 s63, v31, s61                       // inclusive tile prefix
s_add_u32 s14, s14, s61
s_add_u32 s14, s14, 1                              // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last1:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit1:
s_ff1_i32_b32 s60, s59                             // ff1(cmp_hi)
s_add_u32 s60, s60, 32
s_ff1_i32_b32 s61, s58                             // ff1(cmp_lo)
s_cmp_eq_i32 s61, -1
s_cselect_b32 s61, s60, s61
label_GG_WaveSearch_Select1:
v_readlane_b32 s16, v8, s61
v_readlane_b32 s17, v9, s61
v_readlane_b32 s18, v10, s61
v_readlane_b32 s19, v11, s61
v_readlane_b32 s60, v30, s61                       // tiles of the gemm
v_readlane_b32 s63, v31, s61                       // inclusive tile prefix
s_add_u32 s14, s14, s61
s_add_u32 s14, s14, 65                             // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last2:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit2:
s_ff1_i32_b32 s60, s59                             // ff1(cmp_hi)
s_add_u32 s60, s60, 32
s_ff1_i32_b32 s61, s58                             // ff1(cmp_lo)
s_cmp_eq_i32 s61, -1
s_cselect_b32 s61, s60, s61
label_GG_WaveSearch_Select2:
v_readlane_b32 s16, v12, s61
v_readlane_b32 s17, v13, s61
v_readlane_b32 s18, v14, s61
v_readlane_b32 s19, v15, s61
v_readlane_b32 s60, v30, s61                       // tiles of the gemm
v_readlane_b32 s63, v31, s61                       // inclusive tile prefix
s_add_u32 s14, s14, s61
s_add_u32 s14, s14, 129                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last3:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit3:
s_ff1_i32_b32 s60, s59                             // ff1(cmp_hi)
s_add_u32 s60, s60, 32
s_ff1_i32_b32 s61, s58                             // ff1(cmp_lo)
s_cmp_eq_i32 s61, -1
s_cselect_b32 s61, s60, s61
label_GG_WaveSearch_Select3:
v_readlane_b32 s16, v16, s61
v_readlane_b32 s17, v17, s61
v_readlane_b32 s18, v18, s61
v_readlane_b32 s19, v19, s61
v_readlane_b32 s60, v30, s61                       // tiles of the gemm
v_readlane_b32 s63, v31, s61                       // inclusive tile prefix
s_add_u32 s14, s14, s61
s_add_u32 s14, s14, 193                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last4:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit4:
s_ff1_i32_b32 s60, s59                             // ff1(cmp_hi)
s_add_u32 s60, s60, 32
s_ff1_i32_b32 s61, s58                             // ff1(cmp_lo)
s_cmp_eq_i32 s61, -1
s_cselect_b32 s61, s60, s61
label_GG_WaveSearch_Select4:
v_readlane_b32 s16, v20, s61
v_readlane_b32 s17, v21, s61
v_readlane_b32 s18, v22, s61
v_readlane_b32 s19, v23, s61
v_readlane_b32 s60, v30, s61                       // tiles of the gemm
v_readlane_b32 s63, v31, s61                       // inclusive tile prefix
s_add_u32 s14, s14, s61
s_add_u32 s14, s14, 257                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last5:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit5:
s_ff1_i32_b32 s60, s59                             // ff1(cmp_hi)
s_add_u32 s60, s60, 32
s_ff1_i32_b32 s61, s58                             // ff1(cmp_lo)
s_cmp_eq_i32 s61, -1
s_cselect_b32 s61, s60, s61
label_GG_WaveSearch_Select5:
v_readlane_b32 s16, v24, s61
v_readlane_b32 s17, v25, s61
v_readlane_b32 s18, v26, s61
v_readlane_b32 s19, v27, s61
v_readlane_b32 s60, v30, s61                       // tiles of the gemm
v_readlane_b32 s63, v31, s61                       // inclusive tile prefix
s_add_u32 s14, s14, s61
s_add_u32 s14, s14, 321                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_OneGemm:

/* Grouped Gemm:: prefetch 1 arg load */
s_mov_b32 s14, 1
s_mov_b32 s63, 0
s_load_dwordx4 s[16:19], s[56:57], s62

/* Grouped Gemm:: noLoadLoop */
label_wgTable_noLoadLoop:
s_waitcnt lgkmcnt(0)
s_lshr_b32 s60, s16, 6                             // s60 = s16 / 64
s_and_b32 s58, 63, s16                             // s58 = s16 % 64
s_addc_u32 s60, s60, 0
s_lshr_b32 s61, s17, 5                             // s61 = s17 / 32
s_and_b32 s58, 31, s17                             // s58 = s17 % 32
s_addc_u32 s61, s61, 0
s_mul_i32 s60, s60, s61
s_mul_i32 s60, s60, s18
s_and_b32 s56, s[sgprGSU], 0xfff                   // Restore GSU
s_mul_i32 s60, s60, s56
s_add_u32 s63, s63, s60
s_cmp_lt_u32 s[sgprWorkGroup0], s63                // wg < tiles of every gemm?
s_cbranch_scc1 label_GG_HasTile
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_HasTile:

/* Grouped Gemm:: gemmIndex found */
label_FOUND:
s_sub_u32 s57, s14, 1
s_sub_u32 s56, s63, s60
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s56
/* Check if custom structure pointer is null */
s_and_b32 s64, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s64, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalStruct            // branch if ArgType == 2

/* Grouped Gemm: offset argument address to gemm */
/* Grouped Gemm: offset address from wg_table_start to args_start */
s_lshl2_add_u32 s[sgprKernArgAddress], s55, s[sgprKernArgAddress]
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0
/* Grouped Gemm: offset address from args_start to gemm_start */
s_mul_i32 s57, s57, 160                            // KernArgAddressOffset
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], s57
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0

/* Load Kernel Args */
s_load_dwordx16 s[20:35], s[sgprKernArgAddress:sgprKernArgAddress+1], 16 // 16
s_load_dwordx8 s[36:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 80 // 80
s_load_dwordx2 s[44:45], s[sgprKernArgAddress:sgprKernArgAddress+1], 112 // 112
s_branch label_LoadExternalStructEnd
label_LoadExternalStruct:
/* Grouped Gemm: offset address from args_start to gemm_start */
s_mul_i32 s57, s57, 260
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], s57
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0
s_load_dwordx2 s[sgprAddressD:sgprAddressD+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x10
s_load_dwordx2 s[sgprAddressC:sgprAddressC+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x18
s_load_dwordx2 s[sgprAddressA:sgprAddressA+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x20
s_load_dwordx2 s[sgprAddressMXSA:sgprAddressMXSA+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x28
s_load_dwordx2 s[sgprAddressB:sgprAddressB+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x30
s_load_dwordx2 s[sgprAddressMXSB:sgprAddressMXSB+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x38
s_load_dwordx2 s[sgprStridesD:sgprStridesD+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x40
s_load_dwordx2 s[sgprStridesC:sgprStridesC+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x48
s_load_dwordx2 s[sgprStridesA:sgprStridesA+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x50
s_load_dwordx2 s[sgprStridesMXSA:sgprStridesMXSA+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x58
s_load_dwordx2 s[sgprStridesB:sgprStridesB+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x60
s_load_dwordx2 s[sgprStridesMXSB:sgprStridesMXSB+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x68
s_load_dword s[sgprAlpha], s[sgprKernArgAddress:sgprKernArgAddress+1], 0x70
// Read Beta
s_load_dword s37, s[sgprKernArgAddress:sgprKernArgAddress+1], 128 // 128
label_LoadExternalStructEnd:
s_lshr_b32 s[sgprNumWorkGroups0], s[sgprSizesFree+0], 6 // s[sgprNumWorkGroups0] = s[sgprSizesFree+0] / 64
s_and_b32 s57, 63, s[sgprSizesFree+0]              // s57 = s[sgprSizesFree+0] % 64
s_cmp_gt_u32 s57, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups0], s[sgprNumWorkGroups0], 0 // Increment if remainder > 0
s_lshr_b32 s[sgprNumWorkGroups1], s[sgprSizesFree+1], 5 // s[sgprNumWorkGroups1] = s[sgprSizesFree+1] / 32
s_and_b32 s57, 31, s[sgprSizesFree+1]              // s57 = s[sgprSizesFree+1] % 32
s_cmp_gt_u32 s57, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups1], s[sgprNumWorkGroups1], 0 // Increment if remainder > 0
s_waitcnt lgkmcnt(0)                               // wait for 92/0 bytes of kern args over preload

/* Early stop if N(SizeFreeJ) == 0 */
s_cmp_eq_u32 s[sgprSizeJ], 0
s_cbranch_scc0 label_NoEarlyStop_N0
label_EarlyStop_if_N_is_0:
s_endpgm
label_NoEarlyStop_N0:

/* remap wg from 1D(idxWG012) to 3D(wg2,wg1,wg0) */
/* wg2 = idxWG012 * smallMagicNumber(1/(numWG0*numWG1)) */
s_mul_i32 s56, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1]
s_and_b32 s57, s[sgprGSU], 0xfff                   // Restore GSU
s_mul_i32 s56, s56, s57
v_cvt_f32_u32 v1, s56                              // s56 = s[sgprWorkGroup0] / s56
v_rcp_iflag_f32 v1, v1                             // s56 = s[sgprWorkGroup0] / s56
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s56 = s[sgprWorkGroup0] / s56
v_mul_lo_u32 v2, v1, s56                           // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprWorkGroup0], v1             // s56 = s[sgprWorkGroup0] / s56
v_mul_lo_u32 v2, v1, s56                           // s56 = s[sgprWorkGroup0] / s56
v_sub_u32 v2, s[sgprWorkGroup0], v2                // s56 = s[sgprWorkGroup0] / s56
v_cmpx_ge_u32 exec, v2, s56                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s56                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s56                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s56                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s56, v1                        // quotient
s_mov_b32 s[sgprWorkGroup2], s56
/* idxWG01 = idxWG012 - wg2 * numWG0 * numWG1 */
s_mul_i32 s56, s[sgprNumWorkGroups1], s[sgprNumWorkGroups0]
s_mul_i32 s56, s56, s[sgprWorkGroup2]
s_mul_i32 s56, s56, s57
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s56
/* wg1 = idxWG01 * smallMagicNumber(1/numWG0) */
v_cvt_f32_u32 v1, s[sgprNumWorkGroups0]            // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_rcp_iflag_f32 v1, v1                             // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups0]         // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprWorkGroup0], v1             // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups0]         // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_sub_u32 v2, s[sgprWorkGroup0], v2                // s56 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s56, v1                        // quotient
s_mov_b32 s[sgprWorkGroup1], s56
/* wg0 = idxWG01 - wg1 * numWG0 */
s_mul_i32 s56, s[sgprWorkGroup1], s[sgprNumWorkGroups0]
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s56

/* Early stop if wg exceed */
s_cmp_ge_u32 s[sgprWorkGroup2], s[sgprSizesFree+2]
s_cbranch_scc0 label_NoEarlyStop_wgExceed
label_EarlyStop_if_wg_exceed:
s_endpgm
label_NoEarlyStop_wgExceed:

label_MultiGemmEnd:
.set sgprSrdA, 56
.set sgprSrdB, 60
.set sgprSrdMXSA, 64
.set sgprSrdMXSB, 68
.set sgprGlobalReadIncsA, 55
.set sgprGlobalReadIncsMXSA, 72
.set sgprGlobalReadIncsB, 73
.set sgprGlobalReadIncsMXSB, 74

/* Short circuit condition if Alpha == 0, then sumDims=0 */
v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0                // s[Alpha] == 0.0f ?
s_cbranch_vccz label_AlphaNonZero                  // branch if s[Alpha] != 0
s_mov_b32 s[sgprSizesSum+0], 0                     // Set summation dim=0 if Alpha == 0
label_AlphaNonZero:
// MXSA group span = roundUp(ceil(K/32), 8) * 32
s_add_u32 s[sgprStridesMXSA], s[sgprSizesSum], 31  // K + 32 - 1
s_lshr_b32 s[sgprStridesMXSA], s[sgprStridesMXSA], 5 // ceil(K/32) = K blocks
s_add_u32 s[sgprStridesMXSA], s[sgprStridesMXSA], 7 // + 8 - 1
s_lshr_b32 s[sgprStridesMXSA], s[sgprStridesMXSA], 3 // roundUp(K blocks, 8) / 8
s_lshl_b32 s[sgprStridesMXSA], s[sgprStridesMXSA], 8 // * 8 blocks * 32 bytes
// MXSB group span = roundUp(ceil(K/32), 8) * 32
s_add_u32 s[sgprStridesMXSB], s[sgprSizesSum], 31  // K + 32 - 1
s_lshr_b32 s[sgprStridesMXSB], s[sgprStridesMXSB], 5 // ceil(K/32) = K blocks
s_add_u32 s[sgprStridesMXSB], s[sgprStridesMXSB], 7 // + 8 - 1
s_lshr_b32 s[sgprStridesMXSB], s[sgprStridesMXSB], 3 // roundUp(K blocks, 8) / 8
s_lshl_b32 s[sgprStridesMXSB], s[sgprStridesMXSB], 8 // * 8 blocks * 32 bytes
/* Number of subtiles for A: 0 */
/* Number of subtiles for B: 0 */

/******************************************/
/* Begin setupNewTile                     */
/******************************************/

/* global read addresses: work-group */
/* graWorkGroup mapping */
s_and_b32 s55, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s55, 1                                // GSU == 1 ?
s_cbranch_scc1 label_GSU                           // branch if GSU == 1
// GSU-not-WGMapRR :nwg1 = (size1J + MT1J - 1) / MT1J;
s_and_b32 s55, s[sgprGSU], 0x4000                  // SCC = (GSUWGMRR == 1) ?
s_cbranch_scc1 label_GSUWGMRR                      // branch if GSUWGMRR == 1
s_and_b32 s55, s[sgprGSU], 0xfff                   // Restore GSU
v_cvt_f32_u32 v1, s55                              // s[sgprWorkGroup1] = s[sgprWorkGroup1] / s55
v_rcp_iflag_f32 v1, v1                             // s[sgprWorkGroup1] = s[sgprWorkGroup1] / s55
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s[sgprWorkGroup1] = s[sgprWorkGroup1] / s55
v_mul_lo_u32 v2, v1, s55                           // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprWorkGroup1], v1             // s[sgprWorkGroup1] = s[sgprWorkGroup1] / s55
v_mul_lo_u32 v2, v1, s55                           // s[sgprWorkGroup1] = s[sgprWorkGroup1] / s55
v_sub_u32 v2, s[sgprWorkGroup1], v2                // s[sgprGSUSumIdx] = s[sgprWorkGroup1] % s55
v_cmpx_ge_u32 exec, v2, s55                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s55                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s55                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s55                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s[sgprWorkGroup1], v1          // quotient
v_readfirstlane_b32 s[sgprGSUSumIdx], v2           // remainder
s_branch label_GSUWGMRR_End
label_GSUWGMRR:
v_cvt_f32_u32 v1, s[sgprNumWorkGroups1]            // s[sgprGSUSumIdx] = s[sgprWorkGroup1] / s[sgprNumWorkGroups1]
v_rcp_iflag_f32 v1, v1                             // s[sgprGSUSumIdx] = s[sgprWorkGroup1] / s[sgprNumWorkGroups1]
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s[sgprGSUSumIdx] = s[sgprWorkGroup1] / s[sgprNumWorkGroups1]
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups1]         // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprWorkGroup1], v1             // s[sgprGSUSumIdx] = s[sgprWorkGroup1] / s[sgprNumWorkGroups1]
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups1]         // s[sgprGSUSumIdx] = s[sgprWorkGroup1] / s[sgprNumWorkGroups1]
v_sub_u32 v2, s[sgprWorkGroup1], v2                // s[sgprWorkGroup1] = s[sgprWorkGroup1] % s[sgprNumWorkGroups1]
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups1]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups1]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups1]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups1]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s[sgprGSUSumIdx], v1           // quotient
v_readfirstlane_b32 s[sgprWorkGroup1], v2          // remainder
label_GSUWGMRR_End:
s_mov_b32 s[sgprGSULog2BpeC], 1
s_mov_b32 s[sgprGSULog2BpeD], 2
s_branch label_GSU_End
label_GSU:
s_mov_b64 s[sgprGSUSumIdx:sgprGSUSumIdx+1], 0      // Set GSUSumIdx to 0
s_mov_b32 s[sgprGSULog2BpeC], 1
s_mov_b32 s[sgprGSULog2BpeD], 1
label_GSU_End:
/* WGM Calculation */
s_mov_b32 s55, s[sgprWGM]                          // Restore WGM
s_sext_i32_i16 s55, s55                            // Restore WGM
s_cmp_gt_i32 s55, 1                                // WGM > 1 ?
s_cbranch_scc1 label_WGMPositive                   // branch if WGM > 1
s_cmp_ge_i32 s55, 0                                // WGM >= 0 ?
s_cbranch_scc1 label_WGM                           // branch if WGM >= 0
s_abs_i32 s55, s55                                 // abs(WGM)
v_cvt_f64_u32 v[2:3], s55                          // s58 = s[sgprWorkGroup0] / s55
v_rcp_f64 v[2:3], v[2:3]                           // s58 = s[sgprWorkGroup0] / s55
v_cvt_f64_u32 v[4:5], s[sgprWorkGroup0]            // s58 = s[sgprWorkGroup0] / s55
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s58 = s[sgprWorkGroup0] / s55
v_cvt_u32_f64 v2, v[2:3]                           // s58 = s[sgprWorkGroup0] / s55
v_mul_lo_u32 v3, v2, s55                           // s58 = s[sgprWorkGroup0] / s55
v_sub_u32 v4, s[sgprWorkGroup0], v3                // s58 = s[sgprWorkGroup0] / s55
v_cmpx_ge_u32 exec, v4, s55                        // s58 = s[sgprWorkGroup0] / s55
v_add_u32 v2, v2, 1                                // s58 = s[sgprWorkGroup0] / s55
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s58, v2                        // quotient
s_mul_i32 s59, s58, s55                            // quotient * non-magic divisor
s_sub_u32 s59, s[sgprWorkGroup0], s59              // WorkGroup0=remainder
s_mul_i32 s59, s59, s[sgprNumWorkGroups1]          // (wg1 % WGM)*NumWorkGroups1
s_add_u32 s59, s59, s[sgprWorkGroup1]              // wgSerial = wg0 + (wg1 % WGM)*NumWorkGroups1
v_cvt_f64_u32 v[2:3], s55                          // s56 = s[sgprNumWorkGroups0] / s55
v_rcp_f64 v[2:3], v[2:3]                           // s56 = s[sgprNumWorkGroups0] / s55
v_cvt_f64_u32 v[4:5], s[sgprNumWorkGroups0]        // s56 = s[sgprNumWorkGroups0] / s55
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s56 = s[sgprNumWorkGroups0] / s55
v_cvt_u32_f64 v2, v[2:3]                           // s56 = s[sgprNumWorkGroups0] / s55
v_mul_lo_u32 v3, v2, s55                           // s56 = s[sgprNumWorkGroups0] / s55
v_sub_u32 v4, s[sgprNumWorkGroups0], v3            // s56 = s[sgprNumWorkGroups0] / s55
v_cmpx_ge_u32 exec, v4, s55                        // s56 = s[sgprNumWorkGroups0] / s55
v_add_u32 v2, v2, 1                                // s56 = s[sgprNumWorkGroups0] / s55
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s56, v2                        // quotient
s_mul_i32 s57, s55, s56                            // quotient * non-magic divisor
s_sub_u32 s57, s[sgprNumWorkGroups0], s57          // NumWorkGroups0=remainder
s_cmp_eq_u32 s57, 0                                // remainder == 0 ?
s_cmov_b32 s57, s55                                // remainder = WGM if remainder == 0
s_cmp_ge_u32 s58, s56                              // blockId >= numFullBlocks ?
s_cselect_b32 s56, s57, s55
v_cvt_f64_u32 v[2:3], s56                          // s[sgprWorkGroup1] = s59 / s56
v_rcp_f64 v[2:3], v[2:3]                           // s[sgprWorkGroup1] = s59 / s56
v_cvt_f64_u32 v[4:5], s59                          // s[sgprWorkGroup1] = s59 / s56
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s[sgprWorkGroup1] = s59 / s56
v_cvt_u32_f64 v2, v[2:3]                           // s[sgprWorkGroup1] = s59 / s56
v_mul_lo_u32 v3, v2, s56                           // s[sgprWorkGroup1] = s59 / s56
v_sub_u32 v4, s59, v3                              // s[sgprWorkGroup1] = s59 / s56
v_cmpx_ge_u32 exec, v4, s56                        // s[sgprWorkGroup1] = s59 / s56
v_add_u32 v2, v2, 1                                // s[sgprWorkGroup1] = s59 / s56
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v3, v2, s56                           // s[sgprWorkGroup1] = s59 / s56
v_sub_u32 v4, s59, v3                              // s[sgprWorkGroup1] = s59 / s56
v_readfirstlane_b32 s[sgprWorkGroup1], v2          // quotient
v_readfirstlane_b32 s[sgprWorkGroup0], v4          // remainder
s_mul_i32 s[sgprWorkGroup0], s[sgprWorkGroup1], s56 // quotient * non-magic divisor
s_sub_u32 s[sgprWorkGroup0], s59, s[sgprWorkGroup0] // WorkGroup0=remainder
s_mul_i32 s58, s58, s55                            // blockId * WGM
s_add_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s58 // wg1 += blockId * WGM
s_branch label_WGM
label_WGMPositive:
s_mov_b32 s55, s55                                 // WGM
v_cvt_f64_u32 v[2:3], s55                          // s58 = s[sgprWorkGroup1] / s55
v_rcp_f64 v[2:3], v[2:3]                           // s58 = s[sgprWorkGroup1] / s55
v_cvt_f64_u32 v[4:5], s[sgprWorkGroup1]            // s58 = s[sgprWorkGroup1] / s55
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s58 = s[sgprWorkGroup1] / s55
v_cvt_u32_f64 v2, v[2:3]                           // s58 = s[sgprWorkGroup1] / s55
v_mul_lo_u32 v3, v2, s55                           // s58 = s[sgprWorkGroup1] / s55
v_sub_u32 v4, s[sgprWorkGroup1], v3                // s58 = s[sgprWorkGroup1] / s55
v_cmpx_ge_u32 exec, v4, s55                        // s58 = s[sgprWorkGroup1] / s55
v_add_u32 v2, v2, 1                                // s58 = s[sgprWorkGroup1] / s55
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s58, v2                        // quotient
s_mul_i32 s59, s58, s55                            // quotient * non-magic divisor
s_sub_u32 s59, s[sgprWorkGroup1], s59              // WorkGroup1=remainder
s_mul_i32 s59, s59, s[sgprNumWorkGroups0]          // (wg1 % WGM)*NumWorkGroups0
s_add_u32 s59, s59, s[sgprWorkGroup0]              // wgSerial = wg0 + (wg1 % WGM)*NumWorkGroups0
v_cvt_f64_u32 v[2:3], s55                          // s56 = s[sgprNumWorkGroups1] / s55
v_rcp_f64 v[2:3], v[2:3]                           // s56 = s[sgprNumWorkGroups1] / s55
v_cvt_f64_u32 v[4:5], s[sgprNumWorkGroups1]        // s56 = s[sgprNumWorkGroups1] / s55
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s56 = s[sgprNumWorkGroups1] / s55
v_cvt_u32_f64 v2, v[2:3]                           // s56 = s[sgprNumWorkGroups1] / s55
v_mul_lo_u32 v3, v2, s55                           // s56 = s[sgprNumWorkGroups1] / s55
v_sub_u32 v4, s[sgprNumWorkGroups1], v3            // s56 = s[sgprNumWorkGroups1] / s55
v_cmpx_ge_u32 exec, v4, s55                        // s56 = s[sgprNumWorkGroups1] / s55
v_add_u32 v2, v2, 1                                // s56 = s[sgprNumWorkGroups1] / s55
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s56, v2                        // quotient
s_mul_i32 s57, s55, s56                            // quotient * non-magic divisor
s_sub_u32 s57, s[sgprNumWorkGroups1], s57          // NumWorkGroups1=remainder
s_cmp_eq_u32 s57, 0                                // remainder == 0 ?
s_cmov_b32 s57, s55                                // remainder = WGM if remainder == 0
s_cmp_ge_u32 s58, s56                              // blockId >= numFullBlocks ?
s_cselect_b32 s56, s57, s55
v_cvt_f64_u32 v[2:3], s56                          // s[sgprWorkGroup0] = s59 / s56
v_rcp_f64 v[2:3], v[2:3]                           // s[sgprWorkGroup0] = s59 / s56
v_cvt_f64_u32 v[4:5], s59                          // s[sgprWorkGroup0] = s59 / s56
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s[sgprWorkGroup0] = s59 / s56
v_cvt_u32_f64 v2, v[2:3]                           // s[sgprWorkGroup0] = s59 / s56
v_mul_lo_u32 v3, v2, s56                           // s[sgprWorkGroup0] = s59 / s56
v_sub_u32 v4, s59, v3                              // s[sgprWorkGroup0] = s59 / s56
v_cmpx_ge_u32 exec, v4, s56                        // s[sgprWorkGroup0] = s59 / s56
v_add_u32 v2, v2, 1                                // s[sgprWorkGroup0] = s59 / s56
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v3, v2, s56                           // s[sgprWorkGroup0] = s59 / s56
v_sub_u32 v4, s59, v3                              // s[sgprWorkGroup0] = s59 / s56
v_readfirstlane_b32 s[sgprWorkGroup0], v2          // quotient
v_readfirstlane_b32 s[sgprWorkGroup1], v4          // remainder
s_mul_i32 s[sgprWorkGroup1], s[sgprWorkGroup0], s56 // quotient * non-magic divisor
s_sub_u32 s[sgprWorkGroup1], s59, s[sgprWorkGroup1] // WorkGroup1=remainder
s_mul_i32 s58, s58, s55                            // blockId * WGM
s_add_u32 s[sgprWorkGroup1], s[sgprWorkGroup1], s58 // wg1 += blockId * WGM
label_WGM:

/******************************************/
/* End setupNewTile                       */
/******************************************/
/* Compute shared offsets used by m0 in DTL loads */
v_lshrrev_b32 v1, 0x6, v[vgprSerial]               // Wave Id
s_mov_b32 s75, 64                                  // A: row offset
v_mov_b32 v4, 0                                    // A: one wave per partition
v_mov_b32 v5, v1                                   // A: partition = waveId
v_lshlrev_b32 v4, 0x3, v4                          // A: local row offset
v_mul_lo_u32 v5, s75, v5                           // A: wave row offset
v_add_u32 v2, v4, v5                               // A: row offset
s_mov_b32 s75, 32                                  // B: row offset
v_mov_b32 v4, 0                                    // B: one wave per partition
v_mov_b32 v5, v1                                   // B: partition = waveId
v_lshlrev_b32 v4, 0x3, v4                          // B: local row offset
v_mul_lo_u32 v5, s75, v5                           // B: wave row offset
v_add_u32 v3, v4, v5                               // B: row offset
v_lshlrev_b32 v2, 0x7, v2                          // Apply wave-specific offset for A
v_lshlrev_b32 v3, 0x7, v3                          // Apply wave-specific offset for B
s_nop 0                                            // Wait for VGPR to be ready
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrA], v2 // Store base LDS offset, will be modified
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrB], v3 // Store base LDS offset, will be modified
s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 0x4000
s_add_u32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], 26624
s_xor_b32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSwapB], s[sgprLocalWriteBaseAddrB], 26624
s_xor_b32 s[sgprSwapB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Compute shared offsets used by m0 in DTL loads */
v_lshrrev_b32 v1, 0x6, v[vgprSerial]               // Wave Id
v_lshlrev_b32 v1, 0xa, v1                          // Apply wave-specific common offset (1024) for A/B
s_nop 0                                            // Wait for VGPR to be ready
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrMXSA], v1 // Store base LDS offset, will be modified
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrMXSB], v1 // Store base LDS offset, will be modified
s_add_u32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], 0x6000
s_add_u32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], 0x6400
s_add_u32 s[sgprSwapMXSA], s[sgprLocalWriteBaseAddrMXSA], 26624
s_xor_b32 s[sgprSwapMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
s_add_u32 s[sgprSwapMXSB], s[sgprLocalWriteBaseAddrMXSB], 26624
s_xor_b32 s[sgprSwapMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]

/* global read addresses: addresses a */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s79, s[sgprWorkGroup0], 64            // WorkGroup[01] * roundup(MT/1)
s_mul_i32 s78, s[sgprWorkGroup0], 64               // WorkGroup[01] * roundup(MT/1)
s_sub_u32 s76, s[sgprSizeI], s78                   // numToEnd = size - WG*MT
s_min_u32 s76, s76, 64                             // min (numBlkToEnd, roundup(MT/1))
s_sub_u32 s76, s76, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s77, s76, s[sgprStrideA0I]            // numLine * stride
s_mul_i32 s76, s76, s[sgprStrideA0I]               // numLine * stride
s_add_u32 s76, s76, 256                            // + DepthU (one K step)
s_lshl_b32 s[sgprSrdA+2], s76, 0                   // buffer_load limit for A (tile-boundary, avoids 32-bit overflow) (multiple bpe)
s_mul_hi_u32 s79, s78, s[sgprStrideA0I]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s78, s78, s[sgprStrideA0I]               // tlu=0, scaled tile-offset by stride
s_and_b32 s76, s[sgprGSU], 0x8000                  // SCC = (GSUC == 1) ?
s_cbranch_scc1 label_GSUC_A                        // branch if GSUC == 1
s_mul_hi_u32 s77, 256, s[sgprGSUSumIdx]            // gsuOffset = DepthU*GSUSumIdx
s_mul_i32 s76, 256, s[sgprGSUSumIdx]               // gsuOffset = DepthU*GSUSumIdx
s_branch label_GSUC_A_End
label_GSUC_A:
s_lshr_b32 s[sgprLoopCounterL], s[sgprSizesSum], 8 // s[LoopCounterL] = s[sgprSizesSum] / 256
s_and_b32 s[sgprGSUSumIdx+1], s[sgprGSU], 0xfff    // Restore GSU
v_cvt_f32_u32 v1, s[sgprGSUSumIdx+1]               // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_rcp_iflag_f32 v1, v1                             // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v2, v1, s[sgprGSUSumIdx+1]            // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprLoopCounterL], v1           // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v2, v1, s[sgprGSUSumIdx+1]            // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_sub_u32 v2, s[sgprLoopCounterL], v2              // s[sgprGSUSumIdx+1] = s[sgprLoopCounterL] % s[sgprGSUSumIdx+1]
v_cmpx_ge_u32 exec, v2, s[sgprGSUSumIdx+1]         // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprGSUSumIdx+1]               // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprGSUSumIdx+1]         // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprGSUSumIdx+1]               // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s[sgprLoopCounterL], v1        // quotient
v_readfirstlane_b32 s[sgprGSUSumIdx+1], v2         // remainder
s_mul_i32 s77, s[sgprLoopCounterL], s[sgprGSUSumIdx] // quotient*GSUSumIdx
s_add_u32 s76, 1, s[sgprLoopCounterL]              // quotient+1
s_add_u32 s77, s77, s[sgprGSUSumIdx+1]             // quotient*GSUSumIdx+remainder
s_mul_i32 s76, s76, s[sgprGSUSumIdx]               // (quotient+1)*GSUSumIdx
s_cmp_lt_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx < numIterPerWgRemainder
s_cselect_b32 s76, s76, s77                        // (quotient+1)*GSUSumIdx if needed
s_mul_hi_u32 s77, s76, 256                         // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
s_mul_i32 s76, s76, 256                            // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
label_GSUC_A_End:
s_add_u32 s78, s78, s76                            // accum GsuOffset term to tilestart
s_addc_u32 s79, s79, s77                           // accum GsuOffset term to tilestart
s_and_b32 s75, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s75, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadA
s_mul_i32 s76, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadA_End
s_add_u32 s76, s76, s[sgprAddressA+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s77, s[sgprAddressA+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdA:sgprSrdA+1], s[76:77], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[76:77], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xb0 // Load batchOffsetA from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdA+0], s[sgprSrdA+0], s76        // Add batch offset to A address (low)
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], s77       // Add batch offset to A address (high)
s_sub_u32 s[sgprSrdA+0], s[sgprSrdA+0], 0          // pre-pad to make room for possible pointer shift
s_subb_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // pre-pad to make room for possible pointer shift
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdA+0], s78, s[sgprSrdA+0]        // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdA+1], s79, s[sgprSrdA+1]       // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadA_End
label_StridedBatchedGemmLoadA:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s77, s[sgprStrideAK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s76, s[sgprStrideAK], s[sgprWorkGroup2]  // Stride*WG
s_add_u32 s78, s78, s76                            // accum wg term to tilestart
s_addc_u32 s79, s79, s77                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdA+0], s[sgprAddressA+0], s78    // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdA+1], s[sgprAddressA+1], s79   // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadA_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdA+3], Srd127_96                 // Set bits 127_96 in SRD

/* global read addresses: addresses mxsa */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s79, s[sgprWorkGroup0], 2             // WorkGroup[01] * roundup(MT/32)
s_mul_i32 s78, s[sgprWorkGroup0], 2                // WorkGroup[01] * roundup(MT/32)
s_add_u32 s76, s[sgprSizeI], 31                    // size + 32 - 1
s_lshr_b32 s76, s76, 5                             // roundup(size/32)
s_sub_u32 s76, s76, s78                            // numBlkToEnd = roundUp(size/32) - tileStart_blk
s_min_u32 s76, s76, 2                              // min (numBlkToEnd, roundup(MT/32))
s_sub_u32 s76, s76, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s77, s76, s[sgprStrideMXSA0I]         // numLine * stride
s_mul_i32 s76, s76, s[sgprStrideMXSA0I]            // numLine * stride
s_add_u32 s[sgprSrdMXSA+2], s76, 256               // buffer_load limit for MXSA
s_mul_hi_u32 s79, s78, s[sgprStrideMXSA0I]         // tlu=0, scaled tile-offset by stride
s_mul_i32 s78, s78, s[sgprStrideMXSA0I]            // tlu=0, scaled tile-offset by stride
s_and_b32 s76, s[sgprGSU], 0x8000                  // SCC = (GSUC == 1) ?
s_cbranch_scc1 label_GSUC_MXSA                     // branch if GSUC == 1
s_mul_hi_u32 s77, 8, s[sgprGSUSumIdx]              // gsuOffset = DepthU*GSUSumIdx
s_mul_i32 s76, 8, s[sgprGSUSumIdx]                 // gsuOffset = DepthU*GSUSumIdx
s_branch label_GSUC_MXSA_End
label_GSUC_MXSA:
s_lshr_b32 s[sgprLoopCounterL], s[sgprSizesSum], 8 // s[LoopCounterL] = s[sgprSizesSum] / 256
s_and_b32 s[sgprGSUSumIdx+1], s[sgprGSU], 0xfff    // Restore GSU
v_cvt_f32_u32 v1, s[sgprGSUSumIdx+1]               // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_rcp_iflag_f32 v1, v1                             // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v2, v1, s[sgprGSUSumIdx+1]            // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprLoopCounterL], v1           // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v2, v1, s[sgprGSUSumIdx+1]            // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_sub_u32 v2, s[sgprLoopCounterL], v2              // s[sgprGSUSumIdx+1] = s[sgprLoopCounterL] % s[sgprGSUSumIdx+1]
v_cmpx_ge_u32 exec, v2, s[sgprGSUSumIdx+1]         // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprGSUSumIdx+1]               // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprGSUSumIdx+1]         // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprGSUSumIdx+1]               // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s[sgprLoopCounterL], v1        // quotient
v_readfirstlane_b32 s[sgprGSUSumIdx+1], v2         // remainder
s_mul_i32 s77, s[sgprLoopCounterL], s[sgprGSUSumIdx] // quotient*GSUSumIdx
s_add_u32 s76, 1, s[sgprLoopCounterL]              // quotient+1
s_add_u32 s77, s77, s[sgprGSUSumIdx+1]             // quotient*GSUSumIdx+remainder
s_mul_i32 s76, s76, s[sgprGSUSumIdx]               // (quotient+1)*GSUSumIdx
s_cmp_lt_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx < numIterPerWgRemainder
s_cselect_b32 s76, s76, s77                        // (quotient+1)*GSUSumIdx if needed
s_mul_hi_u32 s77, s76, 8                           // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
s_mul_i32 s76, s76, 8                              // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
label_GSUC_MXSA_End:
s_add_u32 s78, s78, s76                            // accum GsuOffset term to tilestart
s_addc_u32 s79, s79, s77                           // accum GsuOffset term to tilestart
s_and_b32 s75, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s75, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadMXSA
s_mul_i32 s76, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadMXSA_End
s_add_u32 s76, s76, s[sgprAddressMXSA+0]           // Offsetting to the location [Lower half of address]
s_addc_u32 s77, s[sgprAddressMXSA+1], 0            // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdMXSA:sgprSrdMXSA+1], s[76:77], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[76:77], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xb8 // Load batchOffsetMXSA from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdMXSA+0], s[sgprSrdMXSA+0], s76  // Add batch offset to MXSA address (low)
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], s77 // Add batch offset to MXSA address (high)
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSA+0], s78, s[sgprSrdMXSA+0]  // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSA+1], s79, s[sgprSrdMXSA+1] // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadMXSA_End
label_StridedBatchedGemmLoadMXSA:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s77, s[sgprStrideMXSAK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s76, s[sgprStrideMXSAK], s[sgprWorkGroup2] // Stride*WG
s_add_u32 s78, s78, s76                            // accum wg term to tilestart
s_addc_u32 s79, s79, s77                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSA+0], s[sgprAddressMXSA+0], s78 // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSA+1], s[sgprAddressMXSA+1], s79 // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadMXSA_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdMXSA+3], Srd127_96              // Set bits 127_96 in SRD

/* global read addresses: addresses b */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s79, s[sgprWorkGroup1], 32            // WorkGroup[01] * roundup(MT/1)
s_mul_i32 s78, s[sgprWorkGroup1], 32               // WorkGroup[01] * roundup(MT/1)
s_sub_u32 s76, s[sgprSizeJ], s78                   // numToEnd = size - WG*MT
s_min_u32 s76, s76, 32                             // min (numBlkToEnd, roundup(MT/1))
s_sub_u32 s76, s76, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s77, s76, s[sgprStrideB1J]            // numLine * stride
s_mul_i32 s76, s76, s[sgprStrideB1J]               // numLine * stride
s_add_u32 s76, s76, 256                            // + DepthU (one K step)
s_lshl_b32 s[sgprSrdB+2], s76, 0                   // buffer_load limit for B (tile-boundary, avoids 32-bit overflow) (multiple bpe)
s_mul_hi_u32 s79, s78, s[sgprStrideB1J]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s78, s78, s[sgprStrideB1J]               // tlu=0, scaled tile-offset by stride
s_and_b32 s76, s[sgprGSU], 0x8000                  // SCC = (GSUC == 1) ?
s_cbranch_scc1 label_GSUC_B                        // branch if GSUC == 1
s_mul_hi_u32 s77, 256, s[sgprGSUSumIdx]            // gsuOffset = DepthU*GSUSumIdx
s_mul_i32 s76, 256, s[sgprGSUSumIdx]               // gsuOffset = DepthU*GSUSumIdx
s_branch label_GSUC_B_End
label_GSUC_B:
s_lshr_b32 s[sgprLoopCounterL], s[sgprSizesSum], 8 // s[LoopCounterL] = s[sgprSizesSum] / 256
s_and_b32 s[sgprGSUSumIdx+1], s[sgprGSU], 0xfff    // Restore GSU
v_cvt_f32_u32 v1, s[sgprGSUSumIdx+1]               // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_rcp_iflag_f32 v1, v1                             // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v2, v1, s[sgprGSUSumIdx+1]            // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprLoopCounterL], v1           // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v2, v1, s[sgprGSUSumIdx+1]            // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_sub_u32 v2, s[sgprLoopCounterL], v2              // s[sgprGSUSumIdx+1] = s[sgprLoopCounterL] % s[sgprGSUSumIdx+1]
v_cmpx_ge_u32 exec, v2, s[sgprGSUSumIdx+1]         // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprGSUSumIdx+1]               // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprGSUSumIdx+1]         // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprGSUSumIdx+1]               // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s[sgprLoopCounterL], v1        // quotient
v_readfirstlane_b32 s[sgprGSUSumIdx+1], v2         // remainder
s_mul_i32 s77, s[sgprLoopCounterL], s[sgprGSUSumIdx] // quotient*GSUSumIdx
s_add_u32 s76, 1, s[sgprLoopCounterL]              // quotient+1
s_add_u32 s77, s77, s[sgprGSUSumIdx+1]             // quotient*GSUSumIdx+remainder
s_mul_i32 s76, s76, s[sgprGSUSumIdx]               // (quotient+1)*GSUSumIdx
s_cmp_lt_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx < numIterPerWgRemainder
s_cselect_b32 s76, s76, s77                        // (quotient+1)*GSUSumIdx if needed
s_mul_hi_u32 s77, s76, 256                         // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
s_mul_i32 s76, s76, 256                            // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
label_GSUC_B_End:
s_add_u32 s78, s78, s76                            // accum GsuOffset term to tilestart
s_addc_u32 s79, s79, s77                           // accum GsuOffset term to tilestart
s_and_b32 s75, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s75, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadB
s_mul_i32 s76, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadB_End
s_add_u32 s76, s76, s[sgprAddressB+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s77, s[sgprAddressB+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdB:sgprSrdB+1], s[76:77], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[76:77], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xb8 // Load batchOffsetB from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdB+0], s[sgprSrdB+0], s76        // Add batch offset to B address (low)
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], s77       // Add batch offset to B address (high)
s_sub_u32 s[sgprSrdB+0], s[sgprSrdB+0], 0          // pre-pad to make room for possible pointer shift
s_subb_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // pre-pad to make room for possible pointer shift
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdB+0], s78, s[sgprSrdB+0]        // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdB+1], s79, s[sgprSrdB+1]       // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadB_End
label_StridedBatchedGemmLoadB:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s77, s[sgprStrideBK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s76, s[sgprStrideBK], s[sgprWorkGroup2]  // Stride*WG
s_add_u32 s78, s78, s76                            // accum wg term to tilestart
s_addc_u32 s79, s79, s77                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdB+0], s[sgprAddressB+0], s78    // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdB+1], s[sgprAddressB+1], s79   // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadB_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdB+3], Srd127_96                 // Set bits 127_96 in SRD

/* global read addresses: addresses mxsb */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s79, s[sgprWorkGroup1], 1             // WorkGroup[01] * roundup(MT/32)
s_mul_i32 s78, s[sgprWorkGroup1], 1                // WorkGroup[01] * roundup(MT/32)
s_add_u32 s76, s[sgprSizeJ], 31                    // size + 32 - 1
s_lshr_b32 s76, s76, 5                             // roundup(size/32)
s_sub_u32 s76, s76, s78                            // numBlkToEnd = roundUp(size/32) - tileStart_blk
s_min_u32 s76, s76, 1                              // min (numBlkToEnd, roundup(MT/32))
s_sub_u32 s76, s76, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s77, s76, s[sgprStrideMXSB1J]         // numLine * stride
s_mul_i32 s76, s76, s[sgprStrideMXSB1J]            // numLine * stride
s_add_u32 s[sgprSrdMXSB+2], s76, 256               // buffer_load limit for MXSB
s_mul_hi_u32 s79, s78, s[sgprStrideMXSB1J]         // tlu=0, scaled tile-offset by stride
s_mul_i32 s78, s78, s[sgprStrideMXSB1J]            // tlu=0, scaled tile-offset by stride
s_and_b32 s76, s[sgprGSU], 0x8000                  // SCC = (GSUC == 1) ?
s_cbranch_scc1 label_GSUC_MXSB                     // branch if GSUC == 1
s_mul_hi_u32 s77, 8, s[sgprGSUSumIdx]              // gsuOffset = DepthU*GSUSumIdx
s_mul_i32 s76, 8, s[sgprGSUSumIdx]                 // gsuOffset = DepthU*GSUSumIdx
s_branch label_GSUC_MXSB_End
label_GSUC_MXSB:
s_lshr_b32 s[sgprLoopCounterL], s[sgprSizesSum], 8 // s[LoopCounterL] = s[sgprSizesSum] / 256
s_and_b32 s[sgprGSUSumIdx+1], s[sgprGSU], 0xfff    // Restore GSU
v_cvt_f32_u32 v1, s[sgprGSUSumIdx+1]               // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_rcp_iflag_f32 v1, v1                             // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v2, v1, s[sgprGSUSumIdx+1]            // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprLoopCounterL], v1           // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v2, v1, s[sgprGSUSumIdx+1]            // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_sub_u32 v2, s[sgprLoopCounterL], v2              // s[sgprGSUSumIdx+1] = s[sgprLoopCounterL] % s[sgprGSUSumIdx+1]
v_cmpx_ge_u32 exec, v2, s[sgprGSUSumIdx+1]         // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprGSUSumIdx+1]               // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprGSUSumIdx+1]         // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprGSUSumIdx+1]               // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s[sgprLoopCounterL], v1        // quotient
v_readfirstlane_b32 s[sgprGSUSumIdx+1], v2         // remainder
s_mul_i32 s77, s[sgprLoopCounterL], s[sgprGSUSumIdx] // quotient*GSUSumIdx
s_add_u32 s76, 1, s[sgprLoopCounterL]              // quotient+1
s_add_u32 s77, s77, s[sgprGSUSumIdx+1]             // quotient*GSUSumIdx+remainder
s_mul_i32 s76, s76, s[sgprGSUSumIdx]               // (quotient+1)*GSUSumIdx
s_cmp_lt_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx < numIterPerWgRemainder
s_cselect_b32 s76, s76, s77                        // (quotient+1)*GSUSumIdx if needed
s_mul_hi_u32 s77, s76, 8                           // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
s_mul_i32 s76, s76, 8                              // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
label_GSUC_MXSB_End:
s_add_u32 s78, s78, s76                            // accum GsuOffset term to tilestart
s_addc_u32 s79, s79, s77                           // accum GsuOffset term to tilestart
s_and_b32 s75, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s75, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadMXSB
s_mul_i32 s76, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadMXSB_End
s_add_u32 s76, s76, s[sgprAddressMXSB+0]           // Offsetting to the location [Lower half of address]
s_addc_u32 s77, s[sgprAddressMXSB+1], 0            // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdMXSB:sgprSrdMXSB+1], s[76:77], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[76:77], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xb8 // Load batchOffsetMXSB from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdMXSB+0], s[sgprSrdMXSB+0], s76  // Add batch offset to MXSB address (low)
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], s77 // Add batch offset to MXSB address (high)
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSB+0], s78, s[sgprSrdMXSB+0]  // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSB+1], s79, s[sgprSrdMXSB+1] // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadMXSB_End
label_StridedBatchedGemmLoadMXSB:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s77, s[sgprStrideMXSBK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s76, s[sgprStrideMXSBK], s[sgprWorkGroup2] // Stride*WG
s_add_u32 s78, s78, s76                            // accum wg term to tilestart
s_addc_u32 s79, s79, s77                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSB+0], s[sgprAddressMXSB+0], s78 // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSB+1], s[sgprAddressMXSB+1], s79 // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadMXSB_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdMXSB+3], Srd127_96              // Set bits 127_96 in SRD
/* TileInfo(tc=A, geometry=ABTilePair, mmaTileShape=[16, 128], localMMATileGrid=[4, 2], localSubtileGrid=[4, 2]) */
/* TileInfo(tc=B, geometry=ABTilePair, mmaTileShape=[16, 128], localMMATileGrid=[2, 2], localSubtileGrid=[2, 2]) */
/* TileInfo(tc=MXSA, geometry=MXScaleTilePair, mmaTileShape=[16, 4], localMMATileGrid=[4, 2], localSubtileGrid=[1, 1]) */
/* TileInfo(tc=MXSB, geometry=MXScaleTilePair, mmaTileShape=[16, 4], localMMATileGrid=[2, 2], localSubtileGrid=[1, 1]) */
/* TileInfo(tc=D, geometry=CDTile_1x1, mmaTileShape=[16, 16], localMMATileGrid=[4, 2], localSubtileGrid=[4.0, 2.0]) */
// Allocating v[1, 2] for A GR
// Allocating v[3, 5] for A LR
// Allocating v[4, 6] for A LR Swap
// Allocating v[7, 8] for B GR
// Allocating v[9, 11] for B LR
// Allocating v[10, 12] for B LR Swap
// Allocating v[13] for MXSA GR
// Allocating v[14] for MXSA LR
// Allocating v[15] for MXSA LR Swap
// Allocating v[16] for MXSB GR
// Allocating v[17] for MXSB LR
// Allocating v[18] for MXSB LR Swap
/* GR Offset Calculation for Subtile Based Tiling */
v_lshrrev_b32 v24, 0x6, v[vgprSerial]              // Wave Id
v_and_b32 v25, v[vgprSerial], 63
v_and_b32 v19, v[vgprSerial], 7                    // get col_id in wave for 16B load
v_lshrrev_b32 v21, 0x3, v25                        // row id within wave
/* Swizzling */
v_lshrrev_b32 v26, 0x3, v25                        // row id within wave
v_lshrrev_b32 v26, 0x1, v26                        // lds row id
v_and_b32 v27, v26, 0x1                            // swap_bit = ldsRowId & 1
v_lshlrev_b32 v27, 0x2, v27                        // swap_bit * 4
v_xor_b32 v19, v19, v27                            // FP8 step1: block-swap colIdA
v_mov_b32 v20, v19                                 // colIdB = colIdA
v_and_b32 v27, v24, 0x1                            // wave_half = waveId & 1
v_lshlrev_b32 v27, 0x1, v27                        // rotation = wave_half * 2
s_mov_b32 s79, 64                                  // A: row offset
v_mov_b32 v26, 0                                   // A: one wave per partition
v_mov_b32 v27, v24                                 // A: partition = waveId
v_lshlrev_b32 v26, 0x3, v26                        // A: local row offset
v_mul_lo_u32 v27, s79, v27                         // A: wave row offset
v_add_u32 v22, v26, v27                            // A: row offset
s_mov_b32 s79, 32                                  // B: row offset
v_mov_b32 v26, 0                                   // B: one wave per partition
v_mov_b32 v27, v24                                 // B: partition = waveId
v_lshlrev_b32 v26, 0x3, v26                        // B: local row offset
v_mul_lo_u32 v27, s79, v27                         // B: wave row offset
v_add_u32 v23, v26, v27                            // B: row offset
v_add_u32 v22, v21, v22                            // A: row offset
v_lshlrev_b32 v27, 0x4, v19                        // scale col_id by load_width
v_mul_lo_u32 v26, s[sgprStrideA0I], v22            // A: rowId * stride
v_lshlrev_b32 v26, 0x3, v26                        // A: rowId*stride*bpe
v_lshrrev_b32 v26, 0x3, v26                        // to bytes
v_add_u32 v1, v27, v26                             // A: GR row_offset
v_add_u32 v22, 8, v22                              // A: advance row for GR offset 1
v_and_b32 v27, v19, 0x4                            // A: block_bit = colId & 4
v_and_b32 v26, v19, 0x3                            // A: K_group = colId & 3
v_add_u32 v26, v26, 0x2                            // A: K_group + 2
v_and_b32 v26, v26, 0x3                            // A: (K_group+2) % 4
v_add_u32 v26, v26, v27                            // A: K_group_rot + block_bit
v_lshlrev_b32 v28, 0x4, v26                        // scale col_id by load_width
v_mul_lo_u32 v27, s[sgprStrideA0I], v22            // A: rowId * stride
v_lshlrev_b32 v27, 0x3, v27                        // A: rowId*stride*bpe
v_lshrrev_b32 v27, 0x3, v27                        // to bytes
v_add_u32 v2, v28, v27                             // A: GR row_offset
v_add_u32 v23, v21, v23                            // B: row offset
v_lshlrev_b32 v27, 0x4, v20                        // scale col_id by load_width
v_mul_lo_u32 v26, s[sgprStrideB1J], v23            // B: rowId * stride
v_lshlrev_b32 v26, 0x3, v26                        // B: rowId*stride*bpe
v_lshrrev_b32 v26, 0x3, v26                        // to bytes
v_add_u32 v7, v27, v26                             // B: GR row_offset
v_add_u32 v23, 8, v23                              // B: advance row for GR offset 1
v_and_b32 v27, v20, 0x4                            // B: block_bit = colId & 4
v_and_b32 v26, v20, 0x3                            // B: K_group = colId & 3
v_add_u32 v26, v26, 0x2                            // B: K_group + 2
v_and_b32 v26, v26, 0x3                            // B: (K_group+2) % 4
v_add_u32 v26, v26, v27                            // B: K_group_rot + block_bit
v_lshlrev_b32 v28, 0x4, v26                        // scale col_id by load_width
v_mul_lo_u32 v27, s[sgprStrideB1J], v23            // B: rowId * stride
v_lshlrev_b32 v27, 0x3, v27                        // B: rowId*stride*bpe
v_lshrrev_b32 v27, 0x3, v27                        // to bytes
v_add_u32 v8, v28, v27                             // B: GR row_offset
s_mul_i32 s75, 0x10, s[sgprStrideA0I]              // A: 16 rows offset, stride 16, 1
s_mul_i32 s76, 0x20, s[sgprStrideA0I]              // A: 16 rows offset, stride 16, 2
s_mul_i32 s77, 0x30, s[sgprStrideA0I]              // A: 16 rows offset, stride 16, 3
s_mul_i32 s78, 0x10, s[sgprStrideB1J]              // B: 16 rows offset, stride 16, 1
/* LR Offset Calculation for Subtile Based Tiling */
v_and_b32 v19, v[vgprSerial], 15                   // lane16 = laneId % 16
v_and_b32 v20, v[vgprSerial], 63                   // laneId
v_lshrrev_b32 v20, 0x4, v20                        // lane16Group = laneId // 16
v_lshrrev_b32 v21, 0x3, v19                        // lane16 >> 3 (1 if M-row >= 8)
v_lshlrev_b32 v21, 0x1, v21                        // rotation = 2 * (lane16 >> 3)
v_add_u32 v23, v20, v21                            // lane16Group + rotation
v_and_b32 v23, v23, 0x3                            // finalColId = (lane16Group + rotation) % 4
v_lshrrev_b32 v21, 0x1, v19                        // lane16 >> 1
v_and_b32 v21, v21, 0x1                            // swap_bit
v_lshlrev_b32 v21, 0x2, v21                        // swap_val = swap_bit * 4
v_add_u32 v23, v23, v21                            // colOffset_0 = finalColId + swap_val
v_xor_b32 v24, v23, 0x4                            // colOffset_1 = colOffset_0 ^ 4
v_lshlrev_b32 v22, 0x7, v19                        // rowOffset = lane16 * 128
v_lshlrev_b32 v3, 0x4, v23                         // A: col0 * 16
v_add_u32 v3, v3, v22                              // A: offset[0]
v_lshlrev_b32 v5, 0x4, v24                         // A: col1 * 16
v_add_u32 v5, v5, v22                              // A: offset[1]
v_lshlrev_b32 v9, 0x4, v23                         // B: col0 * 16
v_add_u32 v9, v9, v22                              // B: offset[0]
v_lshlrev_b32 v11, 0x4, v24                        // B: col1 * 16
v_add_u32 v11, v11, v22                            // B: offset[1]
v_lshrrev_b32 v19, 0x6, v[vgprSerial]              // waveId
s_mov_b32 s79, 0x2000                              // A: interleave stride
v_mul_lo_u32 v19, s79, v19
v_add_u32 v3, v3, v19                              // A: wave partition LR offset
v_add_u32 v5, v5, v19                              // A: wave partition LR offset
v_lshrrev_b32 v19, 0x6, v[vgprSerial]              // waveId
s_mov_b32 s79, 0x1000                              // B: interleave stride
v_mul_lo_u32 v19, s79, v19
v_add_u32 v9, v9, v19                              // B: wave partition LR offset
v_add_u32 v11, v11, v19                            // B: wave partition LR offset
s_mov_b32 s79, 16384                               // ldsStartOffsetB
v_add_u32 v9, s79, v9                              // B matrix offset in LDS
v_add_u32 v11, s79, v11                            // B matrix offset in LDS
s_mov_b32 s79, 26624                               // Store Total Lds Size for one buffer
v_add_u32 v4, v3, s79
v_xor_b32 v4, v3, v4
v_add_u32 v6, v5, s79
v_xor_b32 v6, v5, v6
v_add_u32 v10, v9, s79
v_xor_b32 v10, v9, v10
v_add_u32 v12, v11, s79
v_xor_b32 v12, v11, v12
// Computing GR Offset for MXSA
v_lshrrev_b32 v19, 0x4, v[vgprSerial]              // MXSA: groupId = serial / 16, threadId = serial % 16
v_and_b32 v13, 0xf, v[vgprSerial]                  // MXSA: groupId = serial / 16, threadId = serial % 16
s_lshl_b32 s79, s[sgprScaleGroupSpanMXSA], 0       // *= bpe (1)
v_mul_lo_u32 v19, s79, v19                         // Apply scaleMXSA stride to each group
v_lshlrev_b32 v13, 0x4, v13                        // Scale by load width for each thread in group
v_add_u32 v13, v13, v19                            // Final offset calc
// Computing GR Offset for MXSB
v_lshrrev_b32 v19, 0x4, v[vgprSerial]              // MXSB: groupId = serial / 16, threadId = serial % 16
v_and_b32 v16, 0xf, v[vgprSerial]                  // MXSB: groupId = serial / 16, threadId = serial % 16
s_lshl_b32 s79, s[sgprScaleGroupSpanMXSB], 0       // *= bpe (1)
v_mul_lo_u32 v19, s79, v19                         // Apply scaleMXSB stride to each group
v_lshlrev_b32 v16, 0x4, v16                        // Scale by load width for each thread in group
v_add_u32 v16, v16, v19                            // Final offset calc
/* LR Offset Calculation for Scale Tensors */
v_lshrrev_b32 v19, 0x6, v[vgprSerial]              // scale: waveId
v_and_b32 v20, 0, v19                              // scaleMXSA: waveId % 2
s_mov_b32 s79, 512                                 // scaleMXSA: scale region
v_mul_lo_u32 v14, s79, v20                         // scaleMXSA: partition offset
v_lshrrev_b32 v20, 0, v19                          // scaleMXSB: waveId / numWavesM
s_mov_b32 s79, 256                                 // scaleMXSB: scale region
v_mul_lo_u32 v17, s79, v20                         // scaleMXSB: partition offset
v_and_b32 v19, v[vgprSerial], 63                   // scale: laneId
v_lshlrev_b32 v19, 0x2, v19                        // scale: laneId * 4
v_add_u32 v14, v19, v14                            // scaleA: lrOffset = laneId * 4
v_add_u32 v17, v19, v17                            // scaleB: lrOffset = laneId * 4
s_mov_b32 s79, 0x6000                              // scale: LDS offset for A scale
v_add_u32 v14, v14, s79                            // scaleA: +=LDS offset
s_mov_b32 s79, 0x6400                              // scale: LDS offset for B scale
v_add_u32 v17, v17, s79                            // scaleB: +=LDS offset
s_mov_b32 s79, 26624                               // scale: total LDS size for swap
v_add_u32 v15, v14, s79                            // scaleMXSA: LR swap
v_xor_b32 v15, v14, v15                            // scaleMXSA: LR swap
v_add_u32 v18, v17, s79                            // scaleMXSB: LR swap
v_xor_b32 v18, v17, v18                            // scaleMXSB: LR swap
s_lshr_b32 s[sgprLoopCounterL], s[sgprSizesSum+0], 8 // s[sgprLoopCounterL] = s[sgprSizesSum+0] / 256
s_and_b32 s80, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s80, 1                                // GSU == 1 ?
s_cbranch_scc1 label_GSU_1                         // branch if GSU == 1
s_and_b32 s[sgprGSUSumIdx+1], s[sgprGSU], 0xfff    // Restore GSU
v_cvt_f32_u32 v19, s[sgprGSUSumIdx+1]              // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_rcp_iflag_f32 v19, v19                           // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mov_b32 v20, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v19, v20, v19                            // 2^32 / divisor
v_cvt_u32_f32 v19, v19                             // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v20, v19, s[sgprGSUSumIdx+1]          // refine 2^32 / divisor
v_sub_u32 v20, 0, v20                              // refine 2^32 / divisor
v_mul_hi_u32 v20, v19, v20                         // refine 2^32 / divisor
v_add_u32 v19, v19, v20                            // refine 2^32 / divisor
v_mul_hi_u32 v19, s[sgprLoopCounterL], v19         // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v20, v19, s[sgprGSUSumIdx+1]          // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_sub_u32 v20, s[sgprLoopCounterL], v20            // s[sgprGSUSumIdx+1] = s[sgprLoopCounterL] % s[sgprGSUSumIdx+1]
v_cmpx_ge_u32 exec, v20, s[sgprGSUSumIdx+1]        // remainder >= divisor?
v_add_u32 v19, 1, v19                              // quotient + 1
v_sub_u32 v20, v20, s[sgprGSUSumIdx+1]             // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v20, s[sgprGSUSumIdx+1]        // remainder >= divisor?
v_add_u32 v19, 1, v19                              // quotient + 1
v_sub_u32 v20, v20, s[sgprGSUSumIdx+1]             // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s[sgprLoopCounterL], v19       // quotient
v_readfirstlane_b32 s[sgprGSUSumIdx+1], v20        // remainder
s_add_u32 s80, 1, s[sgprLoopCounterL]              // tmp<-numIterMyWg+1
s_cmp_lt_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx < numIterPerWgRemainder
s_cmov_b32 s[sgprLoopCounterL], s80                // numIterMyWg++ if needed
label_GSU_1:
s_mov_b32 s[sgprOrigLoopCounter], s[sgprLoopCounterL] // copy loop counter
// Agprs used for D mma tile 0: [0, 1, 2, 3]
// Agprs used for D mma tile 1: [4, 5, 6, 7]
// Agprs used for D mma tile 2: [8, 9, 10, 11]
// Agprs used for D mma tile 3: [12, 13, 14, 15]
// Agprs used for D mma tile 4: [16, 17, 18, 19]
// Agprs used for D mma tile 5: [20, 21, 22, 23]
// Agprs used for D mma tile 6: [24, 25, 26, 27]
// Agprs used for D mma tile 7: [28, 29, 30, 31]
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // K < DepthU? skip prefetch GR to initC
s_cbranch_scc1 label_SkipPreloopGR                 // K < DepthU: skip prefetch GR, still run initC
/* PRELOOP start */
/* partition=0 subIterK=0 */
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 8064
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 9088
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2048
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s75 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3072
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s75 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 10112
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s75 offen offset:128 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 11136
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s75 offen offset:128 lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4096
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s76 offen offset:0 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5120
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s76 offen offset:0 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 12160
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s76 offen offset:128 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 13184
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s76 offen offset:128 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6144
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s77 offen offset:0 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 7168
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s77 offen offset:0 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 14208
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s77 offen offset:128 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 15232
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s77 offen offset:128 lds // grBaseId = 14, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3968
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4992
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s78 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3072
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s78 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6016
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s78 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7040
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s78 offen offset:128 lds // grBaseId = 6, i= 1
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
buffer_load_dwordx4 v16, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
/* Emit code to swap A GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Scale SRD update: MXSA += 256 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 256      // MXSA: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale SRD update: MXSB += 256 */
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
/* Emit code to swap MXSB GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
label_SkipPreloopGR:
/* Init D vgprTiles to zero */
v_accvgpr_write acc16, 0                           // initD zero-src v16
v_accvgpr_write acc17, 0                           // initD zero-src v17
v_accvgpr_write acc18, 0                           // initD zero-src v18
v_accvgpr_write acc19, 0                           // initD zero-src v19
v_accvgpr_write acc20, 0                           // initD zero-src v20
v_accvgpr_write acc21, 0                           // initD zero-src v21
v_accvgpr_write acc22, 0                           // initD zero-src v22
v_accvgpr_write acc23, 0                           // initD zero-src v23
v_accvgpr_write acc24, 0                           // initD zero-src v24
v_accvgpr_write acc25, 0                           // initD zero-src v25
v_accvgpr_write acc26, 0                           // initD zero-src v26
v_accvgpr_write acc27, 0                           // initD zero-src v27
v_accvgpr_write acc28, 0                           // initD zero-src v28
v_accvgpr_write acc29, 0                           // initD zero-src v29
v_accvgpr_write acc30, 0                           // initD zero-src v30
v_accvgpr_write acc31, 0                           // initD zero-src v31
s_nop 1                                            // wait for vgpr before matrix inst
v_mfma_i32_32x32x16_i8 acc[0:15], acc[16:17], acc[16:17], 0 // initD: [0:15]
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // K < DepthU? initC done, run tail only
s_cbranch_scc1 label_SkipToEnd                     // K < DepthU: jump to tail loop
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[20:23], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[28:31], v3 offset:2048              // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:2048              // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v3 offset:4096              // SubtileA[2, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v5 offset:4096              // SubtileA[2, 0] subIterK=0 read=1
ds_read_b128 v[44:47], v3 offset:6144              // SubtileA[3, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v5 offset:6144              // SubtileA[3, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v9 offset:2048              // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[96:99], v11 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b32 v19, v14 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v116, v14 offset:256                   // scaleMXSA[group1,K=0]: load 4B from LDS
ds_read_b32 v119, v17 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
s_cmp_le_u32 s[sgprLoopCounterL], 1                // LoopCounter LE 1?
s_cbranch_scc1 label_SkipToNLL                     // skip to NLL
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2048
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s75 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3072
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s75 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4096
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s76 offen offset:0 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5120
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s76 offen offset:0 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6144
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s77 offen offset:0 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 7168
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s77 offen offset:0 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s78 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3072
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s78 offen offset:0 lds // grBaseId = 2, i= 1
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
buffer_load_dwordx4 v16, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 8064
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 9088
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 10112
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s75 offen offset:128 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 11136
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s75 offen offset:128 lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 12160
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s76 offen offset:128 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 13184
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s76 offen offset:128 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 14208
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s77 offen offset:128 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 15232
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s77 offen offset:128 lds // grBaseId = 14, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3968
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4992
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6016
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s78 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7040
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s78 offen offset:128 lds // grBaseId = 6, i= 1
s_cmp_le_u32 s[sgprLoopCounterL], 2                // LoopCounter LE 2?
s_cbranch_scc1 label_SkipToNGLL                    // skip to NGLL
/* PRELOOP end */
/* MAINLOOP */
.align 16
label_LoopBeginL:
/* MAINLOOP_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[84:91], acc[0:3], v19, v119 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(26)                                // Wait GR (per-subIterK): A=8 B=4 SA=1 SB=1
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v3 offset:8192              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v5 offset:8192              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v3 offset:10240             // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v5 offset:10240             // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[68:71], v3 offset:12288             // SubtileA[2, 1] subIterK=0 read=0
ds_read_b128 v[72:75], v5 offset:12288             // SubtileA[2, 1] subIterK=0 read=1
ds_read_b128 v[76:79], v3 offset:14336             // SubtileA[3, 1] subIterK=0 read=0
ds_read_b128 v[80:83], v5 offset:14336             // SubtileA[3, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v9 offset:4096            // SubtileB[0, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[20:27], v[92:99], acc[16:19], v19, v119 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
ds_read_b128 v[104:107], v11 offset:4096           // SubtileB[0, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[84:91], acc[4:7], v19, v119 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[108:111], v9 offset:6144            // SubtileB[1, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[28:35], v[92:99], acc[20:23], v19, v119 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[112:115], v11 offset:6144           // SubtileB[1, 1] subIterK=0 read=1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[36:43], v[84:91], acc[8:11], v116, v119 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=0] * B[0,K=0]
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[36:43], v[92:99], acc[24:27], v116, v119 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=0] * B[1,K=0]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[44:51], v[84:91], acc[12:15], v116, v119 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=0] * B[0,K=0]
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2048
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s75 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3072
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s75 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4096
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s76 offen offset:0 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5120
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s76 offen offset:0 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6144
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s77 offen offset:0 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 7168
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s77 offen offset:0 lds // grBaseId = 6, i= 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s78 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3072
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s78 offen offset:0 lds // grBaseId = 2, i= 1
/* Scale SRD update: MXSA += 256 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 256      // MXSA: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[44:51], v[92:99], acc[28:31], v116, v119 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=0] * B[1,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[52:59], v[100:107], acc[0:3], v19, v119 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(25)                                // Wait GR (per-subIterK): A=8 B=4 SA=1 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v3, v3, v4
v_xor_b32 v5, v5, v6
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v9, v9, v10
v_xor_b32 v11, v11, v12
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v14, v14, v15
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v17, v17, v18
ds_read_b128 v[20:23], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[28:31], v3 offset:2048              // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:2048              // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v3 offset:4096              // SubtileA[2, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v5 offset:4096              // SubtileA[2, 0] subIterK=0 read=1
ds_read_b128 v[44:47], v3 offset:6144              // SubtileA[3, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v5 offset:6144              // SubtileA[3, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v9 offset:2048              // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[96:99], v11 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[52:59], v[108:115], acc[16:19], v19, v119 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v117, v14 offset:0                     // scaleMXSA[group0,K=0]: load 4B from LDS
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[60:67], v[100:107], acc[4:7], v19, v119 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b32 v118, v14 offset:256                   // scaleMXSA[group1,K=0]: load 4B from LDS
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[60:67], v[108:115], acc[20:23], v19, v119 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
ds_read_b32 v120, v17 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[68:75], v[100:107], acc[8:11], v116, v119 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=1] * B[0,K=1]
buffer_load_dwordx4 v16, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[68:75], v[108:115], acc[24:27], v116, v119 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=1] * B[1,K=1]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 8064
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[76:83], v[100:107], acc[12:15], v116, v119 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=1] * B[0,K=1]
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 9088
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 10112
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s75 offen offset:128 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 11136
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s75 offen offset:128 lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 12160
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s76 offen offset:128 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 13184
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s76 offen offset:128 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 14208
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s77 offen offset:128 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 15232
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s77 offen offset:128 lds // grBaseId = 14, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3968
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4992
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6016
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s78 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7040
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s78 offen offset:128 lds // grBaseId = 6, i= 1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[76:83], v[108:115], acc[28:31], v116, v119 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=1] * B[1,K=1]
/* MAINLOOP_C0 end */
s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], 1 // dec counterL (copy 0)
s_cmp_eq_u32 s[sgprLoopCounterL], 2                // counterL == 2? (copy 0 exit)
s_cbranch_scc1 label_ExitC0                        // copy 0 exit → NGLL_C0
/* MAINLOOP_C1 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[84:91], acc[0:3], v117, v120 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(26)                                // Wait GR (per-subIterK): A=8 B=4 SA=1 SB=1
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v3 offset:8192              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v5 offset:8192              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v3 offset:10240             // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v5 offset:10240             // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[68:71], v3 offset:12288             // SubtileA[2, 1] subIterK=0 read=0
ds_read_b128 v[72:75], v5 offset:12288             // SubtileA[2, 1] subIterK=0 read=1
ds_read_b128 v[76:79], v3 offset:14336             // SubtileA[3, 1] subIterK=0 read=0
ds_read_b128 v[80:83], v5 offset:14336             // SubtileA[3, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v9 offset:4096            // SubtileB[0, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[20:27], v[92:99], acc[16:19], v117, v120 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
ds_read_b128 v[104:107], v11 offset:4096           // SubtileB[0, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[84:91], acc[4:7], v117, v120 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[108:111], v9 offset:6144            // SubtileB[1, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[28:35], v[92:99], acc[20:23], v117, v120 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[112:115], v11 offset:6144           // SubtileB[1, 1] subIterK=0 read=1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[36:43], v[84:91], acc[8:11], v118, v120 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=0] * B[0,K=0]
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[36:43], v[92:99], acc[24:27], v118, v120 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=0] * B[1,K=0]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[44:51], v[84:91], acc[12:15], v118, v120 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=0] * B[0,K=0]
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2048
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s75 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3072
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s75 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4096
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s76 offen offset:0 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5120
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s76 offen offset:0 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6144
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s77 offen offset:0 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 7168
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s77 offen offset:0 lds // grBaseId = 6, i= 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s78 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3072
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s78 offen offset:0 lds // grBaseId = 2, i= 1
/* Scale SRD update: MXSA += 256 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 256      // MXSA: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[44:51], v[92:99], acc[28:31], v118, v120 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=0] * B[1,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[52:59], v[100:107], acc[0:3], v117, v120 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(25)                                // Wait GR (per-subIterK): A=8 B=4 SA=1 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v3, v3, v4
v_xor_b32 v5, v5, v6
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v9, v9, v10
v_xor_b32 v11, v11, v12
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v14, v14, v15
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v17, v17, v18
ds_read_b128 v[20:23], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[28:31], v3 offset:2048              // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:2048              // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v3 offset:4096              // SubtileA[2, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v5 offset:4096              // SubtileA[2, 0] subIterK=0 read=1
ds_read_b128 v[44:47], v3 offset:6144              // SubtileA[3, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v5 offset:6144              // SubtileA[3, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v9 offset:2048              // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[96:99], v11 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[52:59], v[108:115], acc[16:19], v117, v120 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v19, v14 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[60:67], v[100:107], acc[4:7], v117, v120 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b32 v116, v14 offset:256                   // scaleMXSA[group1,K=0]: load 4B from LDS
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[60:67], v[108:115], acc[20:23], v117, v120 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
ds_read_b32 v119, v17 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[68:75], v[100:107], acc[8:11], v118, v120 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=1] * B[0,K=1]
buffer_load_dwordx4 v16, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[68:75], v[108:115], acc[24:27], v118, v120 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=1] * B[1,K=1]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 8064
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[76:83], v[100:107], acc[12:15], v118, v120 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=1] * B[0,K=1]
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 9088
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 10112
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s75 offen offset:128 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 11136
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s75 offen offset:128 lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 12160
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s76 offen offset:128 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 13184
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s76 offen offset:128 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 14208
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s77 offen offset:128 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 15232
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s77 offen offset:128 lds // grBaseId = 14, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3968
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4992
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6016
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s78 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7040
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s78 offen offset:128 lds // grBaseId = 6, i= 1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[76:83], v[108:115], acc[28:31], v118, v120 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=1] * B[1,K=1]
/* MAINLOOP_C1 end */
s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], 1 // dec counterL (copy 1)
s_cmp_eq_u32 s[sgprLoopCounterL], 2                // counterL == 2? (copy 1 exit)
s_cbranch_scc0 label_LoopBeginL                    // restart mainloop
label_SkipMainloop:
label_SkipToNGLL:
/* NGLL_C1 */
/* NGLL_C1 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[84:91], acc[0:3], v19, v119 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v3 offset:8192              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v5 offset:8192              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v3 offset:10240             // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v5 offset:10240             // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[68:71], v3 offset:12288             // SubtileA[2, 1] subIterK=0 read=0
ds_read_b128 v[72:75], v5 offset:12288             // SubtileA[2, 1] subIterK=0 read=1
ds_read_b128 v[76:79], v3 offset:14336             // SubtileA[3, 1] subIterK=0 read=0
ds_read_b128 v[80:83], v5 offset:14336             // SubtileA[3, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v9 offset:4096            // SubtileB[0, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[20:27], v[92:99], acc[16:19], v19, v119 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
ds_read_b128 v[104:107], v11 offset:4096           // SubtileB[0, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[84:91], acc[4:7], v19, v119 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[108:111], v9 offset:6144            // SubtileB[1, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[28:35], v[92:99], acc[20:23], v19, v119 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[112:115], v11 offset:6144           // SubtileB[1, 1] subIterK=0 read=1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[36:43], v[84:91], acc[8:11], v116, v119 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=0] * B[0,K=0]
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[36:43], v[92:99], acc[24:27], v116, v119 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=0] * B[1,K=0]
/* Scale SRD update: MXSA += 256 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 256      // MXSA: advance SRD by 256 bytes
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[44:51], v[84:91], acc[12:15], v116, v119 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=0] * B[0,K=0]
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[44:51], v[92:99], acc[28:31], v116, v119 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=0] * B[1,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[52:59], v[100:107], acc[0:3], v19, v119 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v3, v3, v4
v_xor_b32 v5, v5, v6
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v9, v9, v10
v_xor_b32 v11, v11, v12
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v14, v14, v15
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v17, v17, v18
ds_read_b128 v[20:23], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[28:31], v3 offset:2048              // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:2048              // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v3 offset:4096              // SubtileA[2, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v5 offset:4096              // SubtileA[2, 0] subIterK=0 read=1
ds_read_b128 v[44:47], v3 offset:6144              // SubtileA[3, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v5 offset:6144              // SubtileA[3, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v9 offset:2048              // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[96:99], v11 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[52:59], v[108:115], acc[16:19], v19, v119 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v117, v14 offset:0                     // scaleMXSA[group0,K=0]: load 4B from LDS
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[60:67], v[100:107], acc[4:7], v19, v119 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b32 v118, v14 offset:256                   // scaleMXSA[group1,K=0]: load 4B from LDS
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[60:67], v[108:115], acc[20:23], v19, v119 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
ds_read_b32 v120, v17 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[68:75], v[100:107], acc[8:11], v116, v119 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[68:75], v[108:115], acc[24:27], v116, v119 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=1] * B[1,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[76:83], v[100:107], acc[12:15], v116, v119 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[76:83], v[108:115], acc[28:31], v116, v119 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=1] * B[1,K=1]
/* NGLL_C1 end */
/* NLL_C1 */
/* NLL_C1 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[84:91], acc[0:3], v117, v120 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v3 offset:8192              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v5 offset:8192              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v3 offset:10240             // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v5 offset:10240             // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[68:71], v3 offset:12288             // SubtileA[2, 1] subIterK=0 read=0
ds_read_b128 v[72:75], v5 offset:12288             // SubtileA[2, 1] subIterK=0 read=1
ds_read_b128 v[76:79], v3 offset:14336             // SubtileA[3, 1] subIterK=0 read=0
ds_read_b128 v[80:83], v5 offset:14336             // SubtileA[3, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v9 offset:4096            // SubtileB[0, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[20:27], v[92:99], acc[16:19], v117, v120 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[104:107], v11 offset:4096           // SubtileB[0, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[84:91], acc[4:7], v117, v120 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
ds_read_b128 v[108:111], v9 offset:6144            // SubtileB[1, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[28:35], v[92:99], acc[20:23], v117, v120 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[112:115], v11 offset:6144           // SubtileB[1, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[36:43], v[84:91], acc[8:11], v118, v120 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[36:43], v[92:99], acc[24:27], v118, v120 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=0] * B[1,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[44:51], v[84:91], acc[12:15], v118, v120 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[44:51], v[92:99], acc[28:31], v118, v120 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=0] * B[1,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[52:59], v[100:107], acc[0:3], v117, v120 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[52:59], v[108:115], acc[16:19], v117, v120 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[60:67], v[100:107], acc[4:7], v117, v120 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v3, v3, v4
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[60:67], v[108:115], acc[20:23], v117, v120 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
v_xor_b32 v5, v5, v6
/* Emit code to swap B LR vgpr offsets */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[68:75], v[100:107], acc[8:11], v118, v120 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=1] * B[0,K=1]
v_xor_b32 v9, v9, v10
v_xor_b32 v11, v11, v12
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[68:75], v[108:115], acc[24:27], v118, v120 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=1] * B[1,K=1]
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v14, v14, v15
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[76:83], v[100:107], acc[12:15], v118, v120 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=1] * B[0,K=1]
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v17, v17, v18
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[76:83], v[108:115], acc[28:31], v118, v120 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=1] * B[1,K=1]
/* NLL_C1 end */
s_branch label_SkipToEnd                           // skip other exit paths
label_ExitC0:
/* NGLL_C0 */
/* NGLL_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[84:91], acc[0:3], v117, v120 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v3 offset:8192              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v5 offset:8192              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v3 offset:10240             // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v5 offset:10240             // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[68:71], v3 offset:12288             // SubtileA[2, 1] subIterK=0 read=0
ds_read_b128 v[72:75], v5 offset:12288             // SubtileA[2, 1] subIterK=0 read=1
ds_read_b128 v[76:79], v3 offset:14336             // SubtileA[3, 1] subIterK=0 read=0
ds_read_b128 v[80:83], v5 offset:14336             // SubtileA[3, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v9 offset:4096            // SubtileB[0, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[20:27], v[92:99], acc[16:19], v117, v120 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
ds_read_b128 v[104:107], v11 offset:4096           // SubtileB[0, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[84:91], acc[4:7], v117, v120 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[108:111], v9 offset:6144            // SubtileB[1, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[28:35], v[92:99], acc[20:23], v117, v120 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[112:115], v11 offset:6144           // SubtileB[1, 1] subIterK=0 read=1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[36:43], v[84:91], acc[8:11], v118, v120 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=0] * B[0,K=0]
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[36:43], v[92:99], acc[24:27], v118, v120 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=0] * B[1,K=0]
/* Scale SRD update: MXSA += 256 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 256      // MXSA: advance SRD by 256 bytes
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[44:51], v[84:91], acc[12:15], v118, v120 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=0] * B[0,K=0]
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[44:51], v[92:99], acc[28:31], v118, v120 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=0] * B[1,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[52:59], v[100:107], acc[0:3], v117, v120 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v3, v3, v4
v_xor_b32 v5, v5, v6
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v9, v9, v10
v_xor_b32 v11, v11, v12
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v14, v14, v15
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v17, v17, v18
ds_read_b128 v[20:23], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[28:31], v3 offset:2048              // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:2048              // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v3 offset:4096              // SubtileA[2, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v5 offset:4096              // SubtileA[2, 0] subIterK=0 read=1
ds_read_b128 v[44:47], v3 offset:6144              // SubtileA[3, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v5 offset:6144              // SubtileA[3, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v9 offset:2048              // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[96:99], v11 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[52:59], v[108:115], acc[16:19], v117, v120 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v19, v14 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[60:67], v[100:107], acc[4:7], v117, v120 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b32 v116, v14 offset:256                   // scaleMXSA[group1,K=0]: load 4B from LDS
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[60:67], v[108:115], acc[20:23], v117, v120 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
ds_read_b32 v119, v17 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[68:75], v[100:107], acc[8:11], v118, v120 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[68:75], v[108:115], acc[24:27], v118, v120 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=1] * B[1,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[76:83], v[100:107], acc[12:15], v118, v120 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[76:83], v[108:115], acc[28:31], v118, v120 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=1] * B[1,K=1]
/* NGLL_C0 end */
label_SkipToNLL:
/* NLL_C0 */
/* NLL_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[84:91], acc[0:3], v19, v119 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v3 offset:8192              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v5 offset:8192              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v3 offset:10240             // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v5 offset:10240             // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[68:71], v3 offset:12288             // SubtileA[2, 1] subIterK=0 read=0
ds_read_b128 v[72:75], v5 offset:12288             // SubtileA[2, 1] subIterK=0 read=1
ds_read_b128 v[76:79], v3 offset:14336             // SubtileA[3, 1] subIterK=0 read=0
ds_read_b128 v[80:83], v5 offset:14336             // SubtileA[3, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v9 offset:4096            // SubtileB[0, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[20:27], v[92:99], acc[16:19], v19, v119 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[104:107], v11 offset:4096           // SubtileB[0, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[84:91], acc[4:7], v19, v119 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
ds_read_b128 v[108:111], v9 offset:6144            // SubtileB[1, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[28:35], v[92:99], acc[20:23], v19, v119 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[112:115], v11 offset:6144           // SubtileB[1, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[36:43], v[84:91], acc[8:11], v116, v119 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[36:43], v[92:99], acc[24:27], v116, v119 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=0] * B[1,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[44:51], v[84:91], acc[12:15], v116, v119 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[44:51], v[92:99], acc[28:31], v116, v119 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=0] * B[1,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[52:59], v[100:107], acc[0:3], v19, v119 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[52:59], v[108:115], acc[16:19], v19, v119 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[60:67], v[100:107], acc[4:7], v19, v119 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v3, v3, v4
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[60:67], v[108:115], acc[20:23], v19, v119 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
v_xor_b32 v5, v5, v6
/* Emit code to swap B LR vgpr offsets */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[68:75], v[100:107], acc[8:11], v116, v119 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=1] * B[0,K=1]
v_xor_b32 v9, v9, v10
v_xor_b32 v11, v11, v12
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[68:75], v[108:115], acc[24:27], v116, v119 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=1] * B[1,K=1]
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v14, v14, v15
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[76:83], v[100:107], acc[12:15], v116, v119 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=1] * B[0,K=1]
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v17, v17, v18
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[76:83], v[108:115], acc[28:31], v116, v119 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=1] * B[1,K=1]
/* NLL_C0 end */
label_SkipToEnd:

// numIterL = LOCAL_SPLITU * min(sizeL % LOCAL_DEPTHU, DEPTHU / LOCAL_SPLITU)
s_and_b32 s[sgprLoopCounterL], 255, s[sgprSizesSum+0] // s[sgprLoopCounterL] = s[sgprSizesSum+0] % 256
s_and_b32 s80, s[sgprGSU], 0x8000                  // SCC = (GSUC == 1) ?
s_cbranch_scc1 label_GSUC_TL                       // branch if GSUC == 1
s_cmp_lg_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx == numIterPerWgRemainder
s_cmov_b32 s[sgprLoopCounterL], 0                  // numIter=0 if gsuSimIdx != numIterPerWgRemainder
s_branch label_GSUC_TL_End
label_GSUC_TL:
s_lshr_b32 s81, s[sgprSizesSum], 8                 // s81 = s[sgprSizesSum] / 256
s_and_b32 s82, s[sgprGSU], 0xfff                   // Restore GSU
v_cvt_f32_u32 v121, s82                            // s80 = s81 / s82
v_rcp_iflag_f32 v121, v121                         // s80 = s81 / s82
v_mov_b32 v122, 0x4f7ffffe                         // 2^32 - 512
v_mul_f32 v121, v122, v121                         // 2^32 / divisor
v_cvt_u32_f32 v121, v121                           // s80 = s81 / s82
v_mul_lo_u32 v122, v121, s82                       // refine 2^32 / divisor
v_sub_u32 v122, 0, v122                            // refine 2^32 / divisor
v_mul_hi_u32 v122, v121, v122                      // refine 2^32 / divisor
v_add_u32 v121, v121, v122                         // refine 2^32 / divisor
v_mul_hi_u32 v121, s81, v121                       // s80 = s81 / s82
v_mul_lo_u32 v122, v121, s82                       // s80 = s81 / s82
v_sub_u32 v122, s81, v122                          // s[sgprGSUSumIdx+1] = s81 % s82
v_cmpx_ge_u32 exec, v122, s82                      // remainder >= divisor?
v_add_u32 v121, 1, v121                            // quotient + 1
v_sub_u32 v122, v122, s82                          // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v122, s82                      // remainder >= divisor?
v_add_u32 v121, 1, v121                            // quotient + 1
v_sub_u32 v122, v122, s82                          // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s80, v121                      // quotient
v_readfirstlane_b32 s[sgprGSUSumIdx+1], v122       // remainder
s_sub_u32 s81, s82, 1                              // GSU-1
s_cmp_eq_u32 s80, 0                                // quotient == 0
s_cselect_b32 s80, s[sgprGSUSumIdx+1], s81         // lastWg = (quotient==0) ? numIterPerWgRemainder : GSU-1
s_cmp_lg_u32 s[sgprGSUSumIdx], s80                 // gsuSumIdx == lastWg
s_cmov_b32 s[sgprLoopCounterL], 0                  // numIter=0 if gsuSumIdx != lastWg
label_GSUC_TL_End:
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // numIterL == 0
s_mov_b32 s[sgprOrigLoopCounter], 0                // repurpose to count each localRead increment
s_cbranch_scc1 label_SkipTailLoopL                 // skip to end of tail loop b/c numIter==0

/* Tighten Srd{A,B}+2 for tail loop: -= (DepthU - roundUp(K_rem,1)) * bpe (* K-row stride when TLU=1) */
s_sub_u32 s80, 256, s[sgprLoopCounterL]            // delta_K = DepthU - K_rem
s_lshl_b32 s81, s80, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdA+2], s[sgprSrdA+2], s81        // SrdA+2 -= delta_bytes (tail-loop tight)
s_lshl_b32 s81, s80, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdB+2], s[sgprSrdB+2], s81        // SrdB+2 -= delta_bytes (tail-loop tight)
/* TAILLOOP */
v_and_b32 v70, 63, v[vgprSerial]                   // tail_kReg = Serial & 63 (Serial % 64)
v_lshrrev_b32 v70, 4, v70                          // tail_kReg >>= 4 (tail_kReg / 16)
v_lshlrev_b32 v71, 5, v70                          // laneK_0 = tail_kReg << 5 (tail_kReg * 32)
v_sub_i32 v72, s[sgprLoopCounterL], v71            // diff = rem - laneK_0 (shared across all subIterK)
/* TAILLOOP start */
/* partition=0 subIterK=0 */
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 8064
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 9088
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2048
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s75 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3072
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s75 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 10112
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s75 offen offset:128 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 11136
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s75 offen offset:128 lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4096
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s76 offen offset:0 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5120
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s76 offen offset:0 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 12160
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s76 offen offset:128 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 13184
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s76 offen offset:128 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6144
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s77 offen offset:0 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 7168
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s77 offen offset:0 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 14208
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], s77 offen offset:128 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 15232
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], s77 offen offset:128 lds // grBaseId = 14, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3968
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4992
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s78 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3072
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s78 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6016
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s78 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7040
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s78 offen offset:128 lds // grBaseId = 6, i= 1
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
buffer_load_dwordx4 v16, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* partition=0 subIterK=1 */
ds_read_b128 v[20:23], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[28:31], v3 offset:2048              // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:2048              // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v3 offset:4096              // SubtileA[2, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v5 offset:4096              // SubtileA[2, 0] subIterK=0 read=1
ds_read_b128 v[44:47], v3 offset:6144              // SubtileA[3, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v5 offset:6144              // SubtileA[3, 0] subIterK=0 read=1
ds_read_b128 v[52:55], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[56:59], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v9 offset:2048              // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v11 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b32 v19, v14 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v68, v14 offset:256                    // scaleMXSA[group1,K=0]: load 4B from LDS
ds_read_b32 v69, v17 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_cmp_lt_i32 s[80:81], v72, 1                      // mask: diff < 1 (laneK_0 >= rem)
v_cndmask_b32 v70, -1, 0, s[80:81]                 // mask = (diff < 1) ? 0 : -1
v_and_b32 v19, v19, v70                            // mask scale vgpr (reuse A/B mask, subIterK=0)
v_and_b32 v68, v68, v70                            // mask scale vgpr (reuse A/B mask, subIterK=0)
v_and_b32 v69, v69, v70                            // mask scale vgpr (reuse A/B mask, subIterK=0)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[52:59], acc[0:3], v19, v69 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[20:27], v[60:67], acc[16:19], v19, v69 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[52:59], acc[4:7], v19, v69 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[28:35], v[60:67], acc[20:23], v19, v69 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[36:43], v[52:59], acc[8:11], v68, v69 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[36:43], v[60:67], acc[24:27], v68, v69 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=0] * B[1,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[44:51], v[52:59], acc[12:15], v68, v69 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[44:51], v[60:67], acc[28:31], v68, v69 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=0] * B[1,K=0]
s_mov_b32 s79, 0x80                                // stage literal 128 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s79              // LoopCounter LE 128?
s_cbranch_scc1 label_SkipTailLoopL                 // early-exit tail after subIterK=0 (no valid K left)
/* partition=0 subIterK=2 */
ds_read_b128 v[20:23], v3 offset:8192              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:8192              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[28:31], v3 offset:10240             // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:10240             // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[36:39], v3 offset:12288             // SubtileA[2, 1] subIterK=0 read=0
ds_read_b128 v[40:43], v5 offset:12288             // SubtileA[2, 1] subIterK=0 read=1
ds_read_b128 v[44:47], v3 offset:14336             // SubtileA[3, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v5 offset:14336             // SubtileA[3, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v9 offset:4096              // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v11 offset:4096             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v9 offset:6144              // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v11 offset:6144             // SubtileB[1, 1] subIterK=0 read=1
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_mov_b32 s79, 0x81                                // stage literal 129 (non-inline)
v_cmp_lt_i32 s[80:81], v72, s79                    // mask: diff < 129 (laneK_1 >= rem)
v_cndmask_b32 v70, -1, 0, s[80:81]                 // mask = (diff < 129) ? 0 : -1
v_and_b32 v19, v19, v70                            // mask scale vgpr (reuse A/B mask, subIterK=1)
v_and_b32 v68, v68, v70                            // mask scale vgpr (reuse A/B mask, subIterK=1)
v_and_b32 v69, v69, v70                            // mask scale vgpr (reuse A/B mask, subIterK=1)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[52:59], acc[0:3], v19, v69 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[20:27], v[60:67], acc[16:19], v19, v69 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[52:59], acc[4:7], v19, v69 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[28:35], v[60:67], acc[20:23], v19, v69 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[36:43], v[52:59], acc[8:11], v68, v69 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,0] += A[2,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[36:43], v[60:67], acc[24:27], v68, v69 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[2,1] += A[2,K=1] * B[1,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[44:51], v[52:59], acc[12:15], v68, v69 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,0] += A[3,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[44:51], v[60:67], acc[28:31], v68, v69 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[3,1] += A[3,K=1] * B[1,K=1]
/* TAILLOOP end */
label_SkipTailLoopL:
.set sgprLocalWriteBaseAddrA, UNDEF
.set sgprLocalWriteBaseAddrB, UNDEF
.set sgprLocalWriteBaseAddrMXSA, UNDEF
.set sgprLocalWriteBaseAddrMXSB, UNDEF
.set sgprSwapA, UNDEF
.set sgprSwapB, UNDEF
.set sgprSwapMXSA, UNDEF
.set sgprSwapMXSB, UNDEF
.set sgprSubtileMGuard, 47
.set sgprSubtileNGuard, 48
/*  ===============================================================  */
/*  =================== Start of post-loop code ===================  */
/*  ===============================================================  */
/* ValuC range: [4-36),  */
.set vgprValuC, 4
label_Summation_End_0:
.set sgprWGM, UNDEF
.set sgprLoopCounterL, UNDEF
.set sgprOrigLoopCounter, UNDEF
.set sgprAddressA, UNDEF
.set sgprAddressMXSA, UNDEF
.set sgprAddressB, UNDEF
.set sgprAddressMXSB, UNDEF
.set sgprStridesA, UNDEF
.set sgprStridesMXSA, UNDEF
.set sgprStridesB, UNDEF
.set sgprStridesMXSB, UNDEF
.set sgprGlobalReadIncsA, UNDEF
.set sgprSrdA, UNDEF
.set sgprSrdB, UNDEF
.set sgprSrdMXSA, UNDEF
.set sgprSrdMXSB, UNDEF
.set sgprGlobalReadIncsMXSA, UNDEF
.set sgprGlobalReadIncsB, UNDEF
.set sgprGlobalReadIncsMXSB, UNDEF
/* load store sgprs */
.set sgprAddressScaleA, 20
.set sgprAddressScaleB, 22
.set sgprAddressScaleAlphaVec, 24
.set sgprAddressBias, 26
.set sgprBiasType, 28
.set sgprBiasStride, 29
s_and_b32 s11, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s11, 1                                // GSU == 1 ?
s_cbranch_scc0 label_GSU_2                         // branch if GSU != 1
/* Check if custom structure pointer is null */
s_and_b32 s11, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s11, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalEpilogueStruct    // branch if ArgType == 2
s_load_dwordx8 s[20:27], s[sgprKernArgAddress:sgprKernArgAddress+1], 120 // 120
s_load_dwordx2 s[28:29], s[sgprKernArgAddress:sgprKernArgAddress+1], 152 // 152
s_branch label_LoadExternalEpilogueStructEnd
label_LoadExternalEpilogueStruct:
s_load_dwordx4 s[20:23], s[sgprKernArgAddress:sgprKernArgAddress+1], 144 // 144
s_load_dwordx4 s[24:27], s[sgprKernArgAddress:sgprKernArgAddress+1], 176 // 176
s_load_dwordx2 s[28:29], s[sgprKernArgAddress:sgprKernArgAddress+1], 192 // 192
label_LoadExternalEpilogueStructEnd:
label_GSU_2:
.set sgprSrdC, 52
.set sgprSrdD, 32
.set sgprSrdScaleAlphaVec, 56
.set sgprSrdBias, 60

/* Mapping of Acc register -> C Vgpr register */
s_nop 1                                            // alpha >= numSgprPreload, wait for kern args before
s_and_b32 s11, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s11, 1                                // GSU == 1 ?
s_cbranch_scc1 label_ArgTypeCheckD                 // Handling General Batched GEMM SRD initialization
s_mov_b64 s[sgprSrdD+0:sgprSrdD+0+1], s[sgprAddressD+0:sgprAddressD+0+1] // init SRD base address
s_branch label_GeneralBatchedGemmSrdInitiationD_End // End of handling General Batched GEMM SRD initialization
label_ArgTypeCheckD:  /// Check if ArgType is for General Batched GEMM for D
s_and_b32 s11, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s11, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_RegularSrdInitializationD
s_branch label_GeneralBatchedGemmSrdInitiationD    // General Batched GEMM, Srd initialized to 0
label_RegularSrdInitializationD:  /// Regular SRD initialization for non-General Batched GEMM for D
s_mov_b64 s[sgprSrdD+0:sgprSrdD+0+1], s[sgprAddressD+0:sgprAddressD+0+1] // init SRD base address
s_branch label_GeneralBatchedGemmSrdInitiationD_End
label_GeneralBatchedGemmSrdInitiationD:  /// Handling General Batched GEMM SRD initialization
s_mov_b64 s[sgprSrdD+0:sgprSrdD+0+1], 0            // init SRD to 0
label_GeneralBatchedGemmSrdInitiationD_End:  /// End of handling General Batched GEMM SRD initialization
s_mov_b32 s[sgprSrdD+2], BufferOOB
s_mov_b32 s[sgprSrdD+3], Srd127_96                 // Set bits 127_96 in post-loop SRD

s_and_b32 s11, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s11, 1                                // GSU == 1 ?
s_cbranch_scc1 label_ArgTypeCheckC                 // Handling General Batched GEMM SRD initialization
s_mov_b64 s[sgprSrdC+0:sgprSrdC+0+1], s[sgprAddressC+0:sgprAddressC+0+1] // init SRD base address
s_branch label_GeneralBatchedGemmSrdInitiationC_End // End of handling General Batched GEMM SRD initialization
label_ArgTypeCheckC:  /// Check if ArgType is for General Batched GEMM for C
s_and_b32 s11, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s11, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_RegularSrdInitializationC
s_branch label_GeneralBatchedGemmSrdInitiationC    // General Batched GEMM, Srd initialized to 0
label_RegularSrdInitializationC:  /// Regular SRD initialization for non-General Batched GEMM for C
s_mov_b64 s[sgprSrdC+0:sgprSrdC+0+1], s[sgprAddressC+0:sgprAddressC+0+1] // init SRD base address
s_branch label_GeneralBatchedGemmSrdInitiationC_End
label_GeneralBatchedGemmSrdInitiationC:  /// Handling General Batched GEMM SRD initialization
s_mov_b64 s[sgprSrdC+0:sgprSrdC+0+1], 0            // init SRD to 0
label_GeneralBatchedGemmSrdInitiationC_End:  /// End of handling General Batched GEMM SRD initialization
s_mov_b32 s[sgprSrdC+2], BufferOOB
s_mov_b32 s[sgprSrdC+3], Srd127_96                 // Set bits 127_96 in post-loop SRD


s_mul_i32 s66, MT1, s[sgprWorkGroup1]              // <- wg1*MT1
s_and_b32 s65, s[sgprGSU], 0xfff                   // Restore GSU
s_mul_hi_u32 s65, s66, s[sgprStrideC1J]            // ScaleC s66 by Stride
s_mul_i32 s64, s66, s[sgprStrideC1J]               // ScaleC s66 by Stride
s_lshl_b64 s[64:65], s[64:65], s[sgprGSULog2BpeC]  // scale by bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s64        // add lo to SRD
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s65       // add hi to SRD
s_and_b32 s65, s[sgprGSU], 0xfff                   // Restore GSU
s_mul_hi_u32 s65, s66, s[sgprStrideD1J]            // ScaleD s66 by Stride
s_mul_i32 s64, s66, s[sgprStrideD1J]               // ScaleD s66 by Stride
s_lshl_b64 s[64:65], s[64:65], s[sgprGSULog2BpeD]  // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s65       // add hi to SRD

s_and_b32 s65, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s65, 1                                // GSU == 1 ?
s_cbranch_scc0 label_StridedBatchedGemmLoadC
s_and_b32 s11, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s11, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc1 label_GeneralBatchedGemmLoadC
label_StridedBatchedGemmLoadC:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s65, s[sgprWorkGroup2], s[sgprStrideCK] // ScaleC s[sgprWorkGroup2] by Stride
s_mul_i32 s64, s[sgprWorkGroup2], s[sgprStrideCK]  // ScaleC s[sgprWorkGroup2] by Stride
s_lshl_b64 s[64:65], s[64:65], s[sgprGSULog2BpeC]  // scale by bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s64        // add lo to SRD
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s65       // add hi to SRD
s_branch label_GeneralBatchedGemmLoadC_End
label_GeneralBatchedGemmLoadC:  /// Computing the Batch Matrix's base address for General Batched GEMM
s_mul_i32 s64, 8, s[sgprWorkGroup2]                // Compute stride in bytes into Pointer Array
s_add_u32 s64, s64, s[sgprAddressC+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s65, s[sgprAddressC+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[64:65], s[64:65], 0               // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for the Matrix Address Load from the Pointer Array
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s64        // Offsetting within the Batch Matrix [Lower half of address]
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s65       // Offsetting within the Batch Matrix [Higher half of address]
s_load_dwordx2 s[64:65], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xa8 // Load batchOffsetC from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s64        // Add matrix address to SRD (low)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s65       // Add matrix address to SRD (high)
label_GeneralBatchedGemmLoadC_End:  /// End of label GeneralBatchedGemmLoadC
s_and_b32 s65, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s65, 1                                // GSU == 1 ?
s_cbranch_scc0 label_StridedBatchedGemmLoadD
s_and_b32 s11, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s11, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc1 label_GeneralBatchedGemmLoadD
label_StridedBatchedGemmLoadD:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s65, s[sgprWorkGroup2], s[sgprStrideDK] // ScaleD s[sgprWorkGroup2] by Stride
s_mul_i32 s64, s[sgprWorkGroup2], s[sgprStrideDK]  // ScaleD s[sgprWorkGroup2] by Stride
s_lshl_b64 s[64:65], s[64:65], s[sgprGSULog2BpeD]  // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s65       // add hi to SRD
s_branch label_GeneralBatchedGemmLoadD_End
label_GeneralBatchedGemmLoadD:  /// Computing the Batch Matrix's base address for General Batched GEMM
s_mul_i32 s64, 8, s[sgprWorkGroup2]                // Compute stride in bytes into Pointer Array
s_add_u32 s64, s64, s[sgprAddressD+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s65, s[sgprAddressD+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[64:65], s[64:65], 0               // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for the Matrix Address Load from the Pointer Array
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // Offsetting within the Batch Matrix [Lower half of address]
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s65       // Offsetting within the Batch Matrix [Higher half of address]
s_load_dwordx2 s[64:65], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xa0 // Load batchOffsetD from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // Add matrix address to SRD (low)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s65       // Add matrix address to SRD (high)
label_GeneralBatchedGemmLoadD_End:  /// End of label GeneralBatchedGemmLoadD

s_and_b32 s11, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s11, 1                                // GSU == 1 ?
s_cbranch_scc1 label_GSU_3                         // branch if GSU == 1
// GSU Output Buffer offset: Free0 + (Free1-1)*StrideC1J + (Free2-1)*StrideCK * GSUIdx * bpe%s
s_mul_hi_u32 s65, s[sgprSizesFree+0], s[sgprGSUSumIdx] // Free0
s_mul_i32 s64, s[sgprSizesFree+0], s[sgprGSUSumIdx] // Free0
s_sub_u32 s66, s[sgprSizesFree+1], 1               // Free1
s_mul_i32 s66, s66, s[sgprGSUSumIdx]               // Free1
s_mul_hi_u32 s67, s66, s[sgprStrideC1J]            // Free1
s_mul_i32 s66, s66, s[sgprStrideC1J]               // Free1
s_add_u32 s64, s64, s66                            // Free1
s_addc_u32 s65, s65, s67                           // Free1
s_sub_u32 s66, s[sgprSizesFree+2], 1               // Free2
s_mul_i32 s66, s66, s[sgprGSUSumIdx]               // Free2
s_mul_hi_u32 s67, s66, s[sgprStrideCK]             // Free2
s_mul_i32 s66, s66, s[sgprStrideCK]                // Free2
s_add_u32 s64, s64, s66                            // Free2
s_addc_u32 s65, s65, s67                           // Free2
s_lshl_b64 s[64:65], s[64:65], 2                   // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // add lo GSU offset to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s65       // add hi GSU offset to SRD
label_GSU_3:
.set sgprGSULog2BpeC, UNDEF
.set sgprAddressC, UNDEF

/* not-LocalSplitU: global write indices */
/* computeStoreVgprs */
v_lshrrev_b32 v6, 6, v[vgprSerial]                 // 6 = Serial / 64
v_lshrrev_b32 v7, 0, v6                            // 7 = 6 / 1
v_lshlrev_b32 v2, 5, v7                            // wave coordination offset 1
v_and_b32 v7, 15, v[vgprSerial]                    // v7 = v[vgprSerial] % 16
v_add_lshl_u32 v2, v7, v2, 0                       // coordination 1 = vwB *(wave_id1 + tid1)
v_mul_lo_u32 v3, v2, s[sgprStrideC1J]              //  offset 1
v_mul_lo_u32 v5, v2, s[sgprStrideD1J]              //  offset 1
v_and_b32 v7, 0, v6                                // v7 = v6 % 1
v_lshlrev_b32 v7, 6, v7                            // wave coordination offset 0
v_and_b32 v1, 63, v[vgprSerial]                    // v1 = v[vgprSerial] % 64
v_lshrrev_b32 v1, 4, v1                            // 1 = 1 / 16
v_lshlrev_b32 v1, 2, v1                            // thread0 * continuous_output
v_add_lshl_u32 v1, v7, v1, 0                       // coordination 0 = vwA *(wave_id0 + tid0)
s_mul_i32 s8, 64, s[sgprWorkGroup0]                // wgp0 * MT0
v_add_u32 v1, s8, v1                               // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
s_mul_i32 s8, 32, s[sgprWorkGroup1]                // wgp1 * MT1
v_add_u32 v2, s8, v2                               // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1

/******************************************/
/* Global Write Elements                  */
/******************************************/
s_waitcnt lgkmcnt(0)                               // wait for 40 bytes of kern args.
s_and_b32 s8, s[sgprGSU], 0xfff                    // Restore GSU
s_cmp_eq_u32 s8, 1                                 // GSU == 1 ?
s_cbranch_scc1 label_GSU_4                         // branch if GSU == 1
.set sgprAddressScaleA, UNDEF
.set sgprAddressScaleB, UNDEF
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprSrdScaleAlphaVec, UNDEF
label_GW_B0_MB:
label_GW_B0_FD0_MB:

/* Edge/NonEdge store path check (M): Size % 64 > 0 -> Edge store; else -> NonEdge store */
s_and_b32 s20, 63, s[sgprSizeI]                    // s20 = s[sgprSizeI] % 64
s_add_u32 s21, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s21                // wg0 >= nwg0-1 ?
s_cselect_b32 s20, s20, 0                          // set rem
s_cmpk_gt_u32 s20, 0                               // rem > 0
s_cbranch_scc1 label_GW_B0_FD0_VW4_MB_Else         // jump if edges required

/* Edge/NonEdge store path check (N (isSize1)): Size % 32 > 0 -> Edge store; else -> NonEdge store */
s_and_b32 s20, 31, s[sgprSizeJ]                    // s20 = s[sgprSizeJ] % 32
s_add_u32 s21, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s21                // wg1 >= nwg1-1
s_cselect_b32 s20, s20, 0                          // set rem
s_cmpk_gt_u32 s20, 0                               // rem > 0
s_cbranch_scc1 label_GW_B0_FD0_VW4_MB_Then         // jump if edges required
label_GW_B0_FD0_VW4_MB_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=8 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (0,2,0,0:vw4); (0,3,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (1,2,0,0:vw4); (1,3,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
/* (d1,vc1,d0,vc0)=(0,0,2,0) */
/* (d1,vc1,d0,vc0)=(0,0,3,0) */
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
/* (d1,vc1,d0,vc0)=(1,0,2,0) */
/* (d1,vc1,d0,vc0)=(1,0,3,0) */
v_add_lshl_u32 v9, v5, v1, 2                       // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+24], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+25], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+26], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+27], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+28], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+29], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+30], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+31], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+32], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+33], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+34], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+35], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+36], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+37], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+38], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+39], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+40], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+41], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+42], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+43], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+44], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+45], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+46], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+47], acc31          // copy acc to vreg[31]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (0, 2, 0, 0), (0, 3, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (1, 2, 0, 0), (1, 3, 0, 0)] */

/* apply mask, calc new C and issue writes */
buffer_store_dwordx4 v[20:23], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[24:27], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // store D
buffer_store_dwordx4 v[28:31], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:128 // store D
buffer_store_dwordx4 v[32:35], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:192 // store D
s_mul_i32 s20, s[sgprStrideD1J], 64                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s20        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_store_dwordx4 v[36:39], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[40:43], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // store D
buffer_store_dwordx4 v[44:47], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:128 // store D
buffer_store_dwordx4 v[48:51], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:192 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End                              // jump to end
label_GW_B0_FD0_VW4_MB_NonEdgeEnd:
label_GW_B0_FD0_VW4_MB_Then:
// edge store (deferred)
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B0_FD0_VW4_Then_Deferred, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_1             // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred
label_ThenDeferredDir_1:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred
/* ============================================================ */
/*  Edge store B0 FD0 VW4 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW4_Then_Deferred_Return:
// jump to end
s_getpc_b64 s[12:13]                               // addr of next instr
s_add_i32 s8, label_GW_End, 4                      // target branch offset
s_cmp_ge_i32 s8, 0                                 // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_1       // jump when positive
s_abs_i32 s8, s8                                   // abs offset
s_sub_u32 s12, s12, s8                             // sub target branch offset
s_subb_u32 s13, s13, 0                             // sub high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End
label_ThenDeferredReturnDir_1:
s_add_u32 s12, s12, s8                             // add target branch offset
s_addc_u32 s13, s13, 0                             // add high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End
label_GW_B0_FD0_VW4_MB_Else:
label_GW_B0_FD0_VW1_MB_Else:
label_GW_B0_FD0_VW1_MB_Then:
// edge store (deferred)
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B0_FD0_VW1_Then_Deferred, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir               // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred
label_ThenDeferredDir:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred
/* ============================================================ */
/*  Edge store B0 FD0 VW1 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW1_Then_Deferred_Return:
// jump to end
s_getpc_b64 s[12:13]                               // addr of next instr
s_add_i32 s8, label_GW_End, 4                      // target branch offset
s_cmp_ge_i32 s8, 0                                 // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir         // jump when positive
s_abs_i32 s8, s8                                   // abs offset
s_sub_u32 s12, s12, s8                             // sub target branch offset
s_subb_u32 s13, s13, 0                             // sub high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End
label_ThenDeferredReturnDir:
s_add_u32 s12, s12, s8                             // add target branch offset
s_addc_u32 s13, s13, 0                             // add high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End
label_GW_End:
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_KernelEnd, 4                  // target branch offset
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_KernelEnd
label_GSU_4:
.set sgprAddressScaleA, 20
.set sgprAddressScaleB, 22
.set sgprAddressScaleAlphaVec, 24
.set sgprSrdScaleAlphaVec, 56
s_mov_b32 s8, 1.0                                  // init as 1
s_cmp_eq_u64 s[sgprAddressScaleA:sgprAddressScaleA+1], 0 // s[AddressScaleA] == 0 ?
s_cbranch_scc1 label_ScaleAValid                   // branch if s[AddressScaleA] == 0
s_load_dword s8, s[sgprAddressScaleA:sgprAddressScaleA+1], 0 // load scaleA
label_ScaleAValid:
s_mov_b32 s11, 1.0                                 // init as 1
s_cmp_eq_u64 s[sgprAddressScaleB:sgprAddressScaleB+1], 0 // s[AddressScaleB] == 0 ?
s_cbranch_scc1 label_ScaleBValid                   // branch if s[AddressScaleB] == 0
s_load_dword s11, s[sgprAddressScaleB:sgprAddressScaleB+1], 0 // load scaleB
label_ScaleBValid:
s_mov_b64 s[sgprSrdScaleAlphaVec+0:sgprSrdScaleAlphaVec+0+1], s[sgprAddressScaleAlphaVec+0:sgprAddressScaleAlphaVec+0+1] // init SRD base address
s_mov_b32 s[sgprSrdScaleAlphaVec+3], Srd127_96     // Set bits 127_96 in post-loop SRD
s_cmp_eq_u64 s[sgprAddressScaleAlphaVec+0:sgprAddressScaleAlphaVec+0+1], 0 // AddressScaleAlphaVec == 0 (null) ?
s_cselect_b32 s[sgprSrdScaleAlphaVec+2], 0, s[sgprSizeI] // num_records = (Address == 0) ? 0 : len

s_mul_i32 s[sgprSrdScaleAlphaVec+2], 0x4, s[sgprSrdScaleAlphaVec+2] // ScaleAlphaVec scaled by BPE
s_add_u32 s12, s[sgprWorkGroup2], 0x1
s_mul_i32 s12, s[sgprBiasStride], s12              // stride * (wg+1)
s_cmp_eq_u32 s12, 0                                // bias stride = 0?
s_cselect_b32 s12, s[sgprSizeI], s12
s_mov_b64 s[sgprSrdBias+0:sgprSrdBias+0+1], s[sgprAddressBias+0:sgprAddressBias+0+1] // init SRD base address
s_mov_b32 s[sgprSrdBias+3], Srd127_96              // Set bits 127_96 in post-loop SRD
s_cmp_eq_u64 s[sgprAddressBias+0:sgprAddressBias+0+1], 0 // AddressBias == 0 (null) ?
s_cselect_b32 s[sgprSrdBias+2], 0, s12             // num_records = (Address == 0) ? 0 : len

label_Load_Biasf32_0:
s_cmpk_lg_u32 s[sgprBiasType], 0                   // BiasType != 0
s_cbranch_scc1 label_Load_Biasbf16_0               // Branch if true

/******************************************/
/* Read vector to LDS                     */
/******************************************/
s_mul_i32 s12, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v10, s12, v[vgprSerial]                  // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x4, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s12, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v8, s12, v10                             // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v8, 0x2, v8                          // Global bias address scaled by BPE
v_lshlrev_b32 v9, 0x2, v10                         // Global scaleAlpha address scaled by BPE
s_mul_i32 s12, 32, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v10, s12, v[vgprSerial]                  // coord 1 = wgp1 * MT1 + thread offset
buffer_load_dword v6, v8, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0 // Load Bias
buffer_load_dword v7, v9, s[sgprSrdScaleAlphaVec:sgprSrdScaleAlphaVec+3], 0 offen offset:0 // Load ScaleAlphaVec
v_lshlrev_b32 v10, 0x2, v[vgprSerial]              // Local address scaled by BPE
s_barrier                                          // wait for all global loads.
s_waitcnt vmcnt(1)                                 // wait for global load
ds_write_b32 v10, v6 offset:0                      // store bias
v_cmp_gt_u32 s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1], s[sgprSrdScaleAlphaVec+2], 0 //  == 0 ?
s_waitcnt vmcnt(0)                                 // wait for global load
v_cndmask_b32 v7, 1.0, v7, s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1] // 1. mul 1 if 0
ds_write_b32 v10, v7 offset:256                    // store scaleAlpha
s_branch label_Load_Bias_End                       // Branch to load bias end
label_Load_Biasbf16_0:
s_cmpk_lg_u32 s[sgprBiasType], 7                   // BiasType != 7
s_cbranch_scc1 label_Load_Bias_End                 // Branch if true

/******************************************/
/* Read vector to LDS                     */
/******************************************/
s_mul_i32 s12, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v10, s12, v[vgprSerial]                  // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x2, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s12, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v8, s12, v10                             // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v8, 0x1, v8                          // Global bias address scaled by BPE
v_lshlrev_b32 v9, 0x2, v10                         // Global scaleAlpha address scaled by BPE
s_mul_i32 s12, 32, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v10, s12, v[vgprSerial]                  // coord 1 = wgp1 * MT1 + thread offset
buffer_load_short_d16 v6, v8, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0 // Load Bias
buffer_load_dword v7, v9, s[sgprSrdScaleAlphaVec:sgprSrdScaleAlphaVec+3], 0 offen offset:0 // Load ScaleAlphaVec
v_lshlrev_b32 v10, 0x2, v[vgprSerial]              // Local address scaled by BPE
s_barrier                                          // wait for all global loads.
s_waitcnt vmcnt(1)                                 // wait for global load
v_cvt_f32_bf16 v6, v6 src0_sel:WORD_0              // cvt bf16 to fp32. 
ds_write_b32 v10, v6 offset:0                      // store bias
v_cmp_gt_u32 s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1], s[sgprSrdScaleAlphaVec+2], 0 //  == 0 ?
s_waitcnt vmcnt(0)                                 // wait for global load
v_cndmask_b32 v7, 1.0, v7, s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1] // 1. mul 1 if 0
ds_write_b32 v10, v7 offset:256                    // store scaleAlpha
s_branch label_Load_Bias_End                       // Branch to load bias end
label_Load_Bias_End:
.set sgprAddressScaleA, UNDEF
.set sgprAddressScaleB, UNDEF
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprSrdScaleAlphaVec, UNDEF
v_mov_b32 v6, s[sgprAlpha]
s_waitcnt lgkmcnt(0)                               // wait for scaleAB load
v_mul_f32 v6, v6, s8
v_mul_f32 v6, v6, s11
s_nop 0                                            // 1 wait states
v_readfirstlane_b32 s[sgprAlpha], v6               // Update Alpha
s_cmpk_eq_u32 s[sgprBeta], 0                       // Beta == 0
s_cbranch_scc0 label_GW_B1_GSU1                    // Branch if Beta is not zero

label_GW_B0_GSU1:
label_GW_B0_FD0_GSU1:

/* Edge/NonEdge store path check (M): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s20, 63, s[sgprSizeI]                    // s20 = s[sgprSizeI] % 64
s_add_u32 s21, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s21                // wg0 >= nwg0-1 ?
s_cselect_b32 s20, s20, 0                          // myRem = last WG ? rem : 0
s_and_b32 s20, s20, 7                              // myRem % 8 (subtile alignment check)
s_cmpk_gt_u32 s20, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B0_FD0_VW4_GSU1_Else       // jump to edge if not subtile-aligned

/* Edge/NonEdge store path check (N (isSize1)): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s20, 31, s[sgprSizeJ]                    // s20 = s[sgprSizeJ] % 32
s_add_u32 s21, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s21                // wg1 >= nwg1-1 ?
s_cselect_b32 s20, s20, 0                          // myRem = last WG ? rem : 0
s_and_b32 s20, s20, 0                              // myRem % 1 (subtile alignment check)
s_cmpk_gt_u32 s20, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B0_FD0_VW4_GSU1_Then       // jump to edge if not subtile-aligned
label_GW_B0_FD0_VW4_GSU1_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=8 */

/* UseSubtileImpl NonEdge guards: numValidD1Steps (MatrixInstM=16) and numValid16NBlocks */
v_readfirstlane_b32 s8, v[vgprSerial]              // lane 0 serial of this wave
s_lshr_b32 s8, s8, 6                               // waveId = serial >> 6
s_and_b32 s8, s8, 0                                // waveIdM = waveId & (numWavesM-1=0)
/* M-guard: numValidD1Steps = min(ceil(max(validM-waveBase,0)/16), MIWaveTile[0]=4) */
s_mul_i32 s[sgprSubtileMGuard], s[sgprWorkGroup0], 64 // WG0 * MT0
s_mul_i32 s8, s8, 64                               // waveBase = waveIdM * waveGroupM(64)
s_add_u32 s8, s8, s[sgprSubtileMGuard]             // totalMOffset = waveBase + WG0*MT0
s_sub_u32 s[sgprSubtileMGuard], s[sgprSizeI], s8   // validM_wave = SizeI - totalMOffset; SCC=1 if OOB
s_cselect_b32 s[sgprSubtileMGuard], 0, s[sgprSubtileMGuard] // remainder = 0 if OOB
s_min_u32 s8, s[sgprSubtileMGuard], 64             // validM_wave = min(remainder, waveGroupM=64) (precomputed for exec mask)
s_add_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 15 // ceil: remainder + (16-1)
s_lshr_b32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 4 // numValidD1Steps = ceil(remainder / 16)
s_min_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 4 // clamp to MIWaveTile[0]=4
/* N-guard: numValid16NBlocks = min(max(validN-waveBaseN,0), waveSpanN=32) >> 4 */
s_mul_i32 s[sgprSubtileNGuard], s[sgprWorkGroup1], 32 // WG1 * MT1
s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], s[sgprSubtileNGuard] // validN = SizeJ - WG1*MT1
s_sub_u32 s11, s[sgprSubtileNGuard], 32            // validN_wave - waveSpanN; SCC=1 if validN_wave < waveSpanN
s_cselect_b32 s[sgprSubtileNGuard], s[sgprSubtileNGuard], 32 // min(validN_wave, waveSpanN)
/* SubtileStoreAlign8: SubtileNGuard stores clamped (not >>4) for arbitrary N mask */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (0,2,0,0:vw4); (0,3,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (1,2,0,0:vw4); (1,3,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v18, v1, s20
v_lshlrev_b32 v18, 0x2, v18                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[52:55], v18 offset:0                // load Bias
ds_read_b128 v[56:59], v18 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
ds_read_b128 v[60:63], v18 offset:64               // load Bias
ds_read_b128 v[64:67], v18 offset:320              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(0,0,2,0) */
ds_read_b128 v[68:71], v18 offset:128              // load Bias
ds_read_b128 v[72:75], v18 offset:384              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(0,0,3,0) */
ds_read_b128 v[76:79], v18 offset:192              // load Bias
ds_read_b128 v[80:83], v18 offset:448              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
/* (d1,vc1,d0,vc0)=(1,0,2,0) */
/* (d1,vc1,d0,vc0)=(1,0,3,0) */
v_add_lshl_u32 v9, v5, v1, 1                       // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+24], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+25], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+26], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+27], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+28], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+29], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+30], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+31], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+32], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+33], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+34], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+35], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+36], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+37], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+38], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+39], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+40], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+41], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+42], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+43], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+44], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+45], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+46], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+47], acc31          // copy acc to vreg[31]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (0, 2, 0, 0), (0, 3, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (1, 2, 0, 0), (1, 3, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+28:vgprValuC+28+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+30:vgprValuC+30+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+32:vgprValuC+32+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+32:vgprValuC+32+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+34:vgprValuC+34+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+34:vgprValuC+34+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+36:vgprValuC+36+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+36:vgprValuC+36+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+38:vgprValuC+38+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+38:vgprValuC+38+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+40:vgprValuC+40+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+40:vgprValuC+40+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+42:vgprValuC+42+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+42:vgprValuC+42+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+44:vgprValuC+44+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+44:vgprValuC+44+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+46:vgprValuC+46+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+46:vgprValuC+46+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v10, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v14, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v10, v10                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v10, v10                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v10, v10, v14, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v14, 2, v10                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v15, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v15, 4, v15                          // lane_group = lane_id >> 4
v_lshlrev_b32 v15, 3, v15                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(6)                               // dscnt(6) = 8 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[56:57], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(56)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[58:59], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(56)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[52:53], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[54:55], v[vgprValuC+18:vgprValuC+18+1] // C += bias

s_waitcnt lgkmcnt(4)                               // dscnt(4) = 8 - 2 (bias) - 2 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[64:65], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[66:67], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[60:61], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[62:63], v[vgprValuC+22:vgprValuC+22+1] // C += bias

s_waitcnt lgkmcnt(2)                               // dscnt(2) = 8 - 3 (bias) - 3 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[72:73], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(72)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[74:75], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(72)(2)
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[68:69], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[70:71], v[vgprValuC+26:vgprValuC+26+1] // C += bias

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 8 - 4 (bias) - 4 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], v[80:81], v[vgprValuC+28:vgprValuC+28+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], v[82:83], v[vgprValuC+30:vgprValuC+30+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[vgprValuC+28:vgprValuC+28+1], v[76:77], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[vgprValuC+30:vgprValuC+30+1], v[78:79], v[vgprValuC+30:vgprValuC+30+1] // C += bias
v_pk_mul_f32 v[vgprValuC+32:vgprValuC+32+1], v[56:57], v[vgprValuC+32:vgprValuC+32+1] // *= ScaleAlphaVecVMulPK(56)(0)
v_pk_mul_f32 v[vgprValuC+34:vgprValuC+34+1], v[58:59], v[vgprValuC+34:vgprValuC+34+1] // *= ScaleAlphaVecVMulPK(56)(2)
v_pk_add_f32 v[vgprValuC+32:vgprValuC+32+1], v[52:53], v[vgprValuC+32:vgprValuC+32+1] // C += bias
v_pk_add_f32 v[vgprValuC+34:vgprValuC+34+1], v[54:55], v[vgprValuC+34:vgprValuC+34+1] // C += bias
v_pk_mul_f32 v[vgprValuC+36:vgprValuC+36+1], v[64:65], v[vgprValuC+36:vgprValuC+36+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+38:vgprValuC+38+1], v[66:67], v[vgprValuC+38:vgprValuC+38+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_pk_add_f32 v[vgprValuC+36:vgprValuC+36+1], v[60:61], v[vgprValuC+36:vgprValuC+36+1] // C += bias
v_pk_add_f32 v[vgprValuC+38:vgprValuC+38+1], v[62:63], v[vgprValuC+38:vgprValuC+38+1] // C += bias
v_pk_mul_f32 v[vgprValuC+40:vgprValuC+40+1], v[72:73], v[vgprValuC+40:vgprValuC+40+1] // *= ScaleAlphaVecVMulPK(72)(0)
v_pk_mul_f32 v[vgprValuC+42:vgprValuC+42+1], v[74:75], v[vgprValuC+42:vgprValuC+42+1] // *= ScaleAlphaVecVMulPK(72)(2)
v_pk_add_f32 v[vgprValuC+40:vgprValuC+40+1], v[68:69], v[vgprValuC+40:vgprValuC+40+1] // C += bias
v_pk_add_f32 v[vgprValuC+42:vgprValuC+42+1], v[70:71], v[vgprValuC+42:vgprValuC+42+1] // C += bias
v_pk_mul_f32 v[vgprValuC+44:vgprValuC+44+1], v[80:81], v[vgprValuC+44:vgprValuC+44+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+46:vgprValuC+46+1], v[82:83], v[vgprValuC+46:vgprValuC+46+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[vgprValuC+44:vgprValuC+44+1], v[76:77], v[vgprValuC+44:vgprValuC+44+1] // C += bias
v_pk_add_f32 v[vgprValuC+46:vgprValuC+46+1], v[78:79], v[vgprValuC+46:vgprValuC+46+1] // C += bias
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_1      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N0_end_1   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_4     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v10, v[vgprValuC+16], v[vgprValuC+17] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+18], v[vgprValuC+19] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // sba=1 tt0=0[2:3] -> bf16

/* ds_bpermute in-place: gather packed dwords from partner lane-group */
ds_bpermute_b32 v10, v14, v10                      // perm dword 0
ds_bpermute_b32 v11, v14, v11                      // perm dword 1
ds_bpermute_b32 v12, v14, v12                      // perm dword 2
ds_bpermute_b32 v13, v14, v13                      // perm dword 3
v_add_u32 v16, v9, v15                             // adjusted D addr = addrDVgpr + lane_group*8
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_8               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 1                              // validM_wave * 2
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_8:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_8               // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_8               // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_8:
label_align8_n_done_8:
s_waitcnt lgkmcnt(0)                               // wait for ds_bpermute (lgkmcnt=0)

/* v_permlane32_swap_b32: swap across lane-32 boundary */
v_permlane32_swap_b32 v10, v12                     // swap dwords 0↔2
v_permlane32_swap_b32 v11, v13                     // swap dwords 1↔3
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[10:13], v16, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_4              // skip scalar fallback
label_subtile_scalar_fallback_4:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v12, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v13, v12, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v12, 1, v13                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v12, v12, v15                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 128              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v12, v12, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v10, v[vgprValuC+16], v[vgprValuC+17] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+18], v[vgprValuC+19] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_9               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_9:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_9               // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_9               // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_9:
label_align8_n_done_9:
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[10:11], v12, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_4:  /// after paired/fallback store tt0=1
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // quick-exit: numValidMBlocks > 2? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N0_end_1   // quick-exit: M OOB at blockIdxM=2, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 3              // paired store: both M-blocks valid? (MGuard > 3)
s_cbranch_scc0 label_subtile_scalar_fallback_5     // only d0=2 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=2 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v10, v[vgprValuC+24], v[vgprValuC+25] // sba=0 tt0=2[0:1] -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+26], v[vgprValuC+27] // sba=0 tt0=2[2:3] -> bf16
v_cvt_pk_bf16_f32 v12, v[vgprValuC+28], v[vgprValuC+29] // sba=1 tt0=2[0:1] -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+30], v[vgprValuC+31] // sba=1 tt0=2[2:3] -> bf16

/* ds_bpermute in-place: gather packed dwords from partner lane-group */
ds_bpermute_b32 v10, v14, v10                      // perm dword 0
ds_bpermute_b32 v11, v14, v11                      // perm dword 1
ds_bpermute_b32 v12, v14, v12                      // perm dword 2
ds_bpermute_b32 v13, v14, v13                      // perm dword 3
v_add_u32 v16, v9, v15                             // adjusted D addr = addrDVgpr + lane_group*8
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 4              // SubtileMGuard > 4? (block fully interior)
s_cbranch_scc1 label_align8_m_done_10              // interior M block -> mask stays -1
s_sub_u32 s22, s8, 32                              // validRows = validM_wave - 32
s_cselect_b32 s22, 0, s22                          // clamp to 0
s_lshl_b32 s22, s22, 1                             // validRows * 2
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_10:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_10              // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_10              // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_10:
label_align8_n_done_10:
s_waitcnt lgkmcnt(0)                               // wait for ds_bpermute (lgkmcnt=0)

/* v_permlane32_swap_b32: swap across lane-32 boundary */
v_permlane32_swap_b32 v10, v12                     // swap dwords 0↔2
v_permlane32_swap_b32 v11, v13                     // swap dwords 1↔3
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[10:13], v16, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // 16bit paired dwordx4 store tt0=2,3
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_5              // skip scalar fallback
label_subtile_scalar_fallback_5:  /// scalar fallback for d0=2 when d0=3 is OOB

/* bf16 orphan subtile tt0=2: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v12, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v13, v12, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v12, 1, v13                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v12, v12, v15                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 128              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v12, v12, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v10, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 3              // SubtileMGuard > 3? (block fully interior)
s_cbranch_scc1 label_align8_m_done_11              // interior M block -> mask stays -1
s_sub_u32 s22, s8, 32                              // validRows = validM_wave - 32
s_cselect_b32 s22, 0, s22                          // clamp to 0
s_lshl_b32 s22, s22, 2                             // validRows * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_11:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_11              // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_11              // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_11:
label_align8_n_done_11:
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[10:11], v12, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // orphan tt0=2 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_5:  /// after paired/fallback store tt0=3
label_subtile_skip_store_N0_end_1:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s20, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s20        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_1      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N1_end_1   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_6     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v10, v[vgprValuC+32], v[vgprValuC+33] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+34], v[vgprValuC+35] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v12, v[vgprValuC+36], v[vgprValuC+37] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+38], v[vgprValuC+39] // sba=1 tt0=0[2:3] -> bf16

/* ds_bpermute in-place: gather packed dwords from partner lane-group */
ds_bpermute_b32 v10, v14, v10                      // perm dword 0
ds_bpermute_b32 v11, v14, v11                      // perm dword 1
ds_bpermute_b32 v12, v14, v12                      // perm dword 2
ds_bpermute_b32 v13, v14, v13                      // perm dword 3
v_add_u32 v16, v9, v15                             // adjusted D addr = addrDVgpr + lane_group*8
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_12              // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 1                              // validM_wave * 2
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_12:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_12              // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_12              // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_12:
label_align8_n_done_12:
s_waitcnt lgkmcnt(0)                               // wait for ds_bpermute (lgkmcnt=0)

/* v_permlane32_swap_b32: swap across lane-32 boundary */
v_permlane32_swap_b32 v10, v12                     // swap dwords 0↔2
v_permlane32_swap_b32 v11, v13                     // swap dwords 1↔3
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[10:13], v16, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_6              // skip scalar fallback
label_subtile_scalar_fallback_6:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v12, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v13, v12, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v12, 1, v13                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v12, v12, v15                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 128              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v12, v12, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v10, v[vgprValuC+32], v[vgprValuC+33] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+34], v[vgprValuC+35] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_13              // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_13:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_13              // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_13              // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_13:
label_align8_n_done_13:
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[10:11], v12, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_6:  /// after paired/fallback store tt0=1
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // quick-exit: numValidMBlocks > 2? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N1_end_1   // quick-exit: M OOB at blockIdxM=2, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 3              // paired store: both M-blocks valid? (MGuard > 3)
s_cbranch_scc0 label_subtile_scalar_fallback_7     // only d0=2 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=2 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v10, v[vgprValuC+40], v[vgprValuC+41] // sba=0 tt0=2[0:1] -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+42], v[vgprValuC+43] // sba=0 tt0=2[2:3] -> bf16
v_cvt_pk_bf16_f32 v12, v[vgprValuC+44], v[vgprValuC+45] // sba=1 tt0=2[0:1] -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+46], v[vgprValuC+47] // sba=1 tt0=2[2:3] -> bf16

/* ds_bpermute in-place: gather packed dwords from partner lane-group */
ds_bpermute_b32 v10, v14, v10                      // perm dword 0
ds_bpermute_b32 v11, v14, v11                      // perm dword 1
ds_bpermute_b32 v12, v14, v12                      // perm dword 2
ds_bpermute_b32 v13, v14, v13                      // perm dword 3
v_add_u32 v16, v9, v15                             // adjusted D addr = addrDVgpr + lane_group*8
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 4              // SubtileMGuard > 4? (block fully interior)
s_cbranch_scc1 label_align8_m_done_14              // interior M block -> mask stays -1
s_sub_u32 s22, s8, 32                              // validRows = validM_wave - 32
s_cselect_b32 s22, 0, s22                          // clamp to 0
s_lshl_b32 s22, s22, 1                             // validRows * 2
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_14:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_14              // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_14              // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_14:
label_align8_n_done_14:
s_waitcnt lgkmcnt(0)                               // wait for ds_bpermute (lgkmcnt=0)

/* v_permlane32_swap_b32: swap across lane-32 boundary */
v_permlane32_swap_b32 v10, v12                     // swap dwords 0↔2
v_permlane32_swap_b32 v11, v13                     // swap dwords 1↔3
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[10:13], v16, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // 16bit paired dwordx4 store tt0=2,3
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_7              // skip scalar fallback
label_subtile_scalar_fallback_7:  /// scalar fallback for d0=2 when d0=3 is OOB

/* bf16 orphan subtile tt0=2: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v12, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v13, v12, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v12, 1, v13                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v12, v12, v15                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 128              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v12, v12, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v10, v[vgprValuC+40], v[vgprValuC+41] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+42], v[vgprValuC+43] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 3              // SubtileMGuard > 3? (block fully interior)
s_cbranch_scc1 label_align8_m_done_15              // interior M block -> mask stays -1
s_sub_u32 s22, s8, 32                              // validRows = validM_wave - 32
s_cselect_b32 s22, 0, s22                          // clamp to 0
s_lshl_b32 s22, s22, 2                             // validRows * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_15:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_15              // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_15              // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_15:
label_align8_n_done_15:
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[10:11], v12, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // orphan tt0=2 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_7:  /// after paired/fallback store tt0=3
label_subtile_skip_store_N1_end_1:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_1:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End_1                            // jump to end
label_GW_B0_FD0_VW4_GSU1_NonEdgeEnd:
label_GW_B0_FD0_VW4_GSU1_Then:
// edge store (deferred)
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B0_FD0_VW4_Then_Deferred_1, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_5             // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_1
label_ThenDeferredDir_5:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_1
/* ============================================================ */
/*  Edge store B0 FD0 VW4 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW4_Then_Deferred_Return_1:
// jump to end
s_getpc_b64 s[12:13]                               // addr of next instr
s_add_i32 s8, label_GW_End_1, 4                    // target branch offset
s_cmp_ge_i32 s8, 0                                 // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_5       // jump when positive
s_abs_i32 s8, s8                                   // abs offset
s_sub_u32 s12, s12, s8                             // sub target branch offset
s_subb_u32 s13, s13, 0                             // sub high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End_1
label_ThenDeferredReturnDir_5:
s_add_u32 s12, s12, s8                             // add target branch offset
s_addc_u32 s13, s13, 0                             // add high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End_1
label_GW_B0_FD0_VW4_GSU1_Else:
label_GW_B0_FD0_VW1_GSU1_Else:
label_GW_B0_FD0_VW1_GSU1_Then:
// edge store (deferred)
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B0_FD0_VW1_Then_Deferred_1, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_4             // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_1
label_ThenDeferredDir_4:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_1
/* ============================================================ */
/*  Edge store B0 FD0 VW1 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW1_Then_Deferred_Return_1:
// jump to end
s_getpc_b64 s[12:13]                               // addr of next instr
s_add_i32 s8, label_GW_End_1, 4                    // target branch offset
s_cmp_ge_i32 s8, 0                                 // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_4       // jump when positive
s_abs_i32 s8, s8                                   // abs offset
s_sub_u32 s12, s12, s8                             // sub target branch offset
s_subb_u32 s13, s13, 0                             // sub high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End_1
label_ThenDeferredReturnDir_4:
s_add_u32 s12, s12, s8                             // add target branch offset
s_addc_u32 s13, s13, 0                             // add high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End_1
label_GW_B1_GSU1:
label_GW_B1_FD0_GSU1:

/* Edge/NonEdge store path check (M): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s20, 63, s[sgprSizeI]                    // s20 = s[sgprSizeI] % 64
s_add_u32 s21, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s21                // wg0 >= nwg0-1 ?
s_cselect_b32 s20, s20, 0                          // myRem = last WG ? rem : 0
s_and_b32 s20, s20, 7                              // myRem % 8 (subtile alignment check)
s_cmpk_gt_u32 s20, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B1_FD0_VW4_GSU1_Else       // jump to edge if not subtile-aligned

/* Edge/NonEdge store path check (N (isSize1)): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s20, 31, s[sgprSizeJ]                    // s20 = s[sgprSizeJ] % 32
s_add_u32 s21, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s21                // wg1 >= nwg1-1 ?
s_cselect_b32 s20, s20, 0                          // myRem = last WG ? rem : 0
s_and_b32 s20, s20, 0                              // myRem % 1 (subtile alignment check)
s_cmpk_gt_u32 s20, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B1_FD0_VW4_GSU1_Then       // jump to edge if not subtile-aligned
label_GW_B1_FD0_VW4_GSU1_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=8 */

/* UseSubtileImpl NonEdge guards: numValidD1Steps (MatrixInstM=16) and numValid16NBlocks */
v_readfirstlane_b32 s8, v[vgprSerial]              // lane 0 serial of this wave
s_lshr_b32 s8, s8, 6                               // waveId = serial >> 6
s_and_b32 s8, s8, 0                                // waveIdM = waveId & (numWavesM-1=0)
/* M-guard: numValidD1Steps = min(ceil(max(validM-waveBase,0)/16), MIWaveTile[0]=4) */
s_mul_i32 s[sgprSubtileMGuard], s[sgprWorkGroup0], 64 // WG0 * MT0
s_mul_i32 s8, s8, 64                               // waveBase = waveIdM * waveGroupM(64)
s_add_u32 s8, s8, s[sgprSubtileMGuard]             // totalMOffset = waveBase + WG0*MT0
s_sub_u32 s[sgprSubtileMGuard], s[sgprSizeI], s8   // validM_wave = SizeI - totalMOffset; SCC=1 if OOB
s_cselect_b32 s[sgprSubtileMGuard], 0, s[sgprSubtileMGuard] // remainder = 0 if OOB
s_min_u32 s8, s[sgprSubtileMGuard], 64             // validM_wave = min(remainder, waveGroupM=64) (precomputed for exec mask)
s_add_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 15 // ceil: remainder + (16-1)
s_lshr_b32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 4 // numValidD1Steps = ceil(remainder / 16)
s_min_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 4 // clamp to MIWaveTile[0]=4
/* N-guard: numValid16NBlocks = min(max(validN-waveBaseN,0), waveSpanN=32) >> 4 */
s_mul_i32 s[sgprSubtileNGuard], s[sgprWorkGroup1], 32 // WG1 * MT1
s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], s[sgprSubtileNGuard] // validN = SizeJ - WG1*MT1
s_sub_u32 s11, s[sgprSubtileNGuard], 32            // validN_wave - waveSpanN; SCC=1 if validN_wave < waveSpanN
s_cselect_b32 s[sgprSubtileNGuard], s[sgprSubtileNGuard], 32 // min(validN_wave, waveSpanN)
/* SubtileStoreAlign8: SubtileNGuard stores clamped (not >>4) for arbitrary N mask */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (0,2,0,0:vw4); (0,3,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (1,2,0,0:vw4); (1,3,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v17, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[52:53], v17, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v18, v1, s20
v_lshlrev_b32 v18, 0x2, v18                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[56:59], v18 offset:0                // load Bias
ds_read_b128 v[60:63], v18 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // subtile C load: numMBlocks > d0=1?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[54:55], v17, s[sgprSrdC:sgprSrdC+3], 0 offen offset:32 // load C
ds_read_b128 v[64:67], v18 offset:64               // load Bias
ds_read_b128 v[68:71], v18 offset:320              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(0,0,2,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // subtile C load: numMBlocks > d0=2?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[72:73], v17, s[sgprSrdC:sgprSrdC+3], 0 offen offset:64 // load C
ds_read_b128 v[76:79], v18 offset:128              // load Bias
ds_read_b128 v[80:83], v18 offset:384              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(0,0,3,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 3              // subtile C load: numMBlocks > d0=3?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[74:75], v17, s[sgprSrdC:sgprSrdC+3], 0 offen offset:96 // load C
ds_read_b128 v[84:87], v18 offset:192              // load Bias
ds_read_b128 v[88:91], v18 offset:448              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // subtile C load: clamped > 16?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s20, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s20        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[92:93], v17, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // subtile C load: numMBlocks > d0=1?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[94:95], v17, s[sgprSrdC:sgprSrdC+3], 0 offen offset:32 // load C
/* (d1,vc1,d0,vc0)=(1,0,2,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // subtile C load: numMBlocks > d0=2?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[96:97], v17, s[sgprSrdC:sgprSrdC+3], 0 offen offset:64 // load C
/* (d1,vc1,d0,vc0)=(1,0,3,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 3              // subtile C load: numMBlocks > d0=3?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[98:99], v17, s[sgprSrdC:sgprSrdC+3], 0 offen offset:96 // load C
v_add_lshl_u32 v9, v5, v1, 1                       // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+24], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+25], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+26], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+27], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+28], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+29], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+30], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+31], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+32], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+33], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+34], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+35], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+36], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+37], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+38], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+39], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+40], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+41], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+42], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+43], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+44], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+45], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+46], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+47], acc31          // copy acc to vreg[31]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (0, 2, 0, 0), (0, 3, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (1, 2, 0, 0), (1, 3, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+28:vgprValuC+28+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+30:vgprValuC+30+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+32:vgprValuC+32+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+32:vgprValuC+32+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+34:vgprValuC+34+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+34:vgprValuC+34+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+36:vgprValuC+36+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+36:vgprValuC+36+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+38:vgprValuC+38+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+38:vgprValuC+38+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+40:vgprValuC+40+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+40:vgprValuC+40+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+42:vgprValuC+42+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+42:vgprValuC+42+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+44:vgprValuC+44+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+44:vgprValuC+44+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+46:vgprValuC+46+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+46:vgprValuC+46+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v10, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v14, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v10, v10                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v10, v10                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v10, v10, v14, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v14, 2, v10                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v15, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v15, 4, v15                          // lane_group = lane_id >> 4
v_lshlrev_b32 v15, 3, v15                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(6), vmcnt(7)                     // vlcnt(7) = 8 - 1 (beta) vscnt(0) dscnt(6) = 8 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[60:61], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(60)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[62:63], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(60)(2)
v_cvt_f32_bf16 v6, v52 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v52 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v53 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v53 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[56:57], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[58:59], v[vgprValuC+18:vgprValuC+18+1] // C += bias

s_waitcnt lgkmcnt(4), vmcnt(6)                     // vlcnt(6) = 8 - 2 (beta) vscnt(0) dscnt(4) = 8 - 2 (bias) - 2 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[68:69], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(68)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[70:71], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(68)(2)
v_cvt_f32_bf16 v6, v54 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v54 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v55 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v55 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[64:65], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[66:67], v[vgprValuC+22:vgprValuC+22+1] // C += bias

s_waitcnt lgkmcnt(2), vmcnt(5)                     // vlcnt(5) = 8 - 3 (beta) vscnt(0) dscnt(2) = 8 - 3 (bias) - 3 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[80:81], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[82:83], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_cvt_f32_bf16 v6, v72 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v72 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v73 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v73 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[76:77], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[78:79], v[vgprValuC+26:vgprValuC+26+1] // C += bias

s_waitcnt lgkmcnt(0), vmcnt(4)                     // vlcnt(4) = 8 - 4 (beta) vscnt(0) dscnt(0) = 8 - 4 (bias) - 4 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], v[88:89], v[vgprValuC+28:vgprValuC+28+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], v[90:91], v[vgprValuC+30:vgprValuC+30+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_cvt_f32_bf16 v6, v74 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+28], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v74 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+29], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v75 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+30], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v75 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+31], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+28:vgprValuC+28+1], v[84:85], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[vgprValuC+30:vgprValuC+30+1], v[86:87], v[vgprValuC+30:vgprValuC+30+1] // C += bias

s_waitcnt vmcnt(3)                                 // vlcnt(3) = 8 - 5 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+32:vgprValuC+32+1], v[60:61], v[vgprValuC+32:vgprValuC+32+1] // *= ScaleAlphaVecVMulPK(60)(0)
v_pk_mul_f32 v[vgprValuC+34:vgprValuC+34+1], v[62:63], v[vgprValuC+34:vgprValuC+34+1] // *= ScaleAlphaVecVMulPK(60)(2)
v_cvt_f32_bf16 v6, v92 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+32], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v92 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+33], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v93 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+34], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v93 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+35], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+32:vgprValuC+32+1], v[56:57], v[vgprValuC+32:vgprValuC+32+1] // C += bias
v_pk_add_f32 v[vgprValuC+34:vgprValuC+34+1], v[58:59], v[vgprValuC+34:vgprValuC+34+1] // C += bias

s_waitcnt vmcnt(2)                                 // vlcnt(2) = 8 - 6 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+36:vgprValuC+36+1], v[68:69], v[vgprValuC+36:vgprValuC+36+1] // *= ScaleAlphaVecVMulPK(68)(0)
v_pk_mul_f32 v[vgprValuC+38:vgprValuC+38+1], v[70:71], v[vgprValuC+38:vgprValuC+38+1] // *= ScaleAlphaVecVMulPK(68)(2)
v_cvt_f32_bf16 v6, v94 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+36], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v94 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+37], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v95 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+38], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v95 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+39], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+36:vgprValuC+36+1], v[64:65], v[vgprValuC+36:vgprValuC+36+1] // C += bias
v_pk_add_f32 v[vgprValuC+38:vgprValuC+38+1], v[66:67], v[vgprValuC+38:vgprValuC+38+1] // C += bias

s_waitcnt vmcnt(1)                                 // vlcnt(1) = 8 - 7 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+40:vgprValuC+40+1], v[80:81], v[vgprValuC+40:vgprValuC+40+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+42:vgprValuC+42+1], v[82:83], v[vgprValuC+42:vgprValuC+42+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_cvt_f32_bf16 v6, v96 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+40], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v96 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+41], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v97 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+42], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v97 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+43], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+40:vgprValuC+40+1], v[76:77], v[vgprValuC+40:vgprValuC+40+1] // C += bias
v_pk_add_f32 v[vgprValuC+42:vgprValuC+42+1], v[78:79], v[vgprValuC+42:vgprValuC+42+1] // C += bias

s_waitcnt vmcnt(0)                                 // vlcnt(0) = 8 - 8 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+44:vgprValuC+44+1], v[88:89], v[vgprValuC+44:vgprValuC+44+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+46:vgprValuC+46+1], v[90:91], v[vgprValuC+46:vgprValuC+46+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_cvt_f32_bf16 v6, v98 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+44], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v98 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+45], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v99 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+46], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v99 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+47], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+44:vgprValuC+44+1], v[84:85], v[vgprValuC+44:vgprValuC+44+1] // C += bias
v_pk_add_f32 v[vgprValuC+46:vgprValuC+46+1], v[86:87], v[vgprValuC+46:vgprValuC+46+1] // C += bias
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end        // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N0_end     // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback       // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v10, v[vgprValuC+16], v[vgprValuC+17] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+18], v[vgprValuC+19] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // sba=1 tt0=0[2:3] -> bf16

/* ds_bpermute in-place: gather packed dwords from partner lane-group */
ds_bpermute_b32 v10, v14, v10                      // perm dword 0
ds_bpermute_b32 v11, v14, v11                      // perm dword 1
ds_bpermute_b32 v12, v14, v12                      // perm dword 2
ds_bpermute_b32 v13, v14, v13                      // perm dword 3
v_add_u32 v16, v9, v15                             // adjusted D addr = addrDVgpr + lane_group*8
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done                 // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 1                              // validM_wave * 2
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done                 // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full                 // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full:
label_align8_n_done:
s_waitcnt lgkmcnt(0)                               // wait for ds_bpermute (lgkmcnt=0)

/* v_permlane32_swap_b32: swap across lane-32 boundary */
v_permlane32_swap_b32 v10, v12                     // swap dwords 0↔2
v_permlane32_swap_b32 v11, v13                     // swap dwords 1↔3
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[10:13], v16, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired                // skip scalar fallback
label_subtile_scalar_fallback:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v12, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v13, v12, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v12, 1, v13                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v12, v12, v15                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 128              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v12, v12, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v10, v[vgprValuC+16], v[vgprValuC+17] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+18], v[vgprValuC+19] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_1               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_1:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_1               // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_1               // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_1:
label_align8_n_done_1:
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[10:11], v12, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired:  /// after paired/fallback store tt0=1
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // quick-exit: numValidMBlocks > 2? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N0_end     // quick-exit: M OOB at blockIdxM=2, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 3              // paired store: both M-blocks valid? (MGuard > 3)
s_cbranch_scc0 label_subtile_scalar_fallback_1     // only d0=2 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=2 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v10, v[vgprValuC+24], v[vgprValuC+25] // sba=0 tt0=2[0:1] -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+26], v[vgprValuC+27] // sba=0 tt0=2[2:3] -> bf16
v_cvt_pk_bf16_f32 v12, v[vgprValuC+28], v[vgprValuC+29] // sba=1 tt0=2[0:1] -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+30], v[vgprValuC+31] // sba=1 tt0=2[2:3] -> bf16

/* ds_bpermute in-place: gather packed dwords from partner lane-group */
ds_bpermute_b32 v10, v14, v10                      // perm dword 0
ds_bpermute_b32 v11, v14, v11                      // perm dword 1
ds_bpermute_b32 v12, v14, v12                      // perm dword 2
ds_bpermute_b32 v13, v14, v13                      // perm dword 3
v_add_u32 v16, v9, v15                             // adjusted D addr = addrDVgpr + lane_group*8
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 4              // SubtileMGuard > 4? (block fully interior)
s_cbranch_scc1 label_align8_m_done_2               // interior M block -> mask stays -1
s_sub_u32 s22, s8, 32                              // validRows = validM_wave - 32
s_cselect_b32 s22, 0, s22                          // clamp to 0
s_lshl_b32 s22, s22, 1                             // validRows * 2
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_2:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_2               // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_2               // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_2:
label_align8_n_done_2:
s_waitcnt lgkmcnt(0)                               // wait for ds_bpermute (lgkmcnt=0)

/* v_permlane32_swap_b32: swap across lane-32 boundary */
v_permlane32_swap_b32 v10, v12                     // swap dwords 0↔2
v_permlane32_swap_b32 v11, v13                     // swap dwords 1↔3
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[10:13], v16, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // 16bit paired dwordx4 store tt0=2,3
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_1              // skip scalar fallback
label_subtile_scalar_fallback_1:  /// scalar fallback for d0=2 when d0=3 is OOB

/* bf16 orphan subtile tt0=2: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v12, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v13, v12, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v12, 1, v13                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v12, v12, v15                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 128              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v12, v12, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v10, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 3              // SubtileMGuard > 3? (block fully interior)
s_cbranch_scc1 label_align8_m_done_3               // interior M block -> mask stays -1
s_sub_u32 s22, s8, 32                              // validRows = validM_wave - 32
s_cselect_b32 s22, 0, s22                          // clamp to 0
s_lshl_b32 s22, s22, 2                             // validRows * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_3:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_3               // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_3               // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_3:
label_align8_n_done_3:
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[10:11], v12, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // orphan tt0=2 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_1:  /// after paired/fallback store tt0=3
label_subtile_skip_store_N0_end:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s20, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s20        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end        // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N1_end     // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_2     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v10, v[vgprValuC+32], v[vgprValuC+33] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+34], v[vgprValuC+35] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v12, v[vgprValuC+36], v[vgprValuC+37] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+38], v[vgprValuC+39] // sba=1 tt0=0[2:3] -> bf16

/* ds_bpermute in-place: gather packed dwords from partner lane-group */
ds_bpermute_b32 v10, v14, v10                      // perm dword 0
ds_bpermute_b32 v11, v14, v11                      // perm dword 1
ds_bpermute_b32 v12, v14, v12                      // perm dword 2
ds_bpermute_b32 v13, v14, v13                      // perm dword 3
v_add_u32 v16, v9, v15                             // adjusted D addr = addrDVgpr + lane_group*8
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_4               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 1                              // validM_wave * 2
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_4:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_4               // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_4               // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_4:
label_align8_n_done_4:
s_waitcnt lgkmcnt(0)                               // wait for ds_bpermute (lgkmcnt=0)

/* v_permlane32_swap_b32: swap across lane-32 boundary */
v_permlane32_swap_b32 v10, v12                     // swap dwords 0↔2
v_permlane32_swap_b32 v11, v13                     // swap dwords 1↔3
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[10:13], v16, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_2              // skip scalar fallback
label_subtile_scalar_fallback_2:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v12, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v13, v12, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v12, 1, v13                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v12, v12, v15                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 128              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v12, v12, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v10, v[vgprValuC+32], v[vgprValuC+33] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+34], v[vgprValuC+35] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_5               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_5:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_5               // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_5               // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_5:
label_align8_n_done_5:
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[10:11], v12, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_2:  /// after paired/fallback store tt0=1
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // quick-exit: numValidMBlocks > 2? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N1_end     // quick-exit: M OOB at blockIdxM=2, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 3              // paired store: both M-blocks valid? (MGuard > 3)
s_cbranch_scc0 label_subtile_scalar_fallback_3     // only d0=2 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=2 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v10, v[vgprValuC+40], v[vgprValuC+41] // sba=0 tt0=2[0:1] -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+42], v[vgprValuC+43] // sba=0 tt0=2[2:3] -> bf16
v_cvt_pk_bf16_f32 v12, v[vgprValuC+44], v[vgprValuC+45] // sba=1 tt0=2[0:1] -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+46], v[vgprValuC+47] // sba=1 tt0=2[2:3] -> bf16

/* ds_bpermute in-place: gather packed dwords from partner lane-group */
ds_bpermute_b32 v10, v14, v10                      // perm dword 0
ds_bpermute_b32 v11, v14, v11                      // perm dword 1
ds_bpermute_b32 v12, v14, v12                      // perm dword 2
ds_bpermute_b32 v13, v14, v13                      // perm dword 3
v_add_u32 v16, v9, v15                             // adjusted D addr = addrDVgpr + lane_group*8
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 4              // SubtileMGuard > 4? (block fully interior)
s_cbranch_scc1 label_align8_m_done_6               // interior M block -> mask stays -1
s_sub_u32 s22, s8, 32                              // validRows = validM_wave - 32
s_cselect_b32 s22, 0, s22                          // clamp to 0
s_lshl_b32 s22, s22, 1                             // validRows * 2
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_6:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_6               // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_6               // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_6:
label_align8_n_done_6:
s_waitcnt lgkmcnt(0)                               // wait for ds_bpermute (lgkmcnt=0)

/* v_permlane32_swap_b32: swap across lane-32 boundary */
v_permlane32_swap_b32 v10, v12                     // swap dwords 0↔2
v_permlane32_swap_b32 v11, v13                     // swap dwords 1↔3
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[10:13], v16, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // 16bit paired dwordx4 store tt0=2,3
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_3              // skip scalar fallback
label_subtile_scalar_fallback_3:  /// scalar fallback for d0=2 when d0=3 is OOB

/* bf16 orphan subtile tt0=2: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v12, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v13, v12, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v12, 1, v13                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v12, v12, v15                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 128              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v12, v12, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v10, v[vgprValuC+40], v[vgprValuC+41] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v11, v[vgprValuC+42], v[vgprValuC+43] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 3              // SubtileMGuard > 3? (block fully interior)
s_cbranch_scc1 label_align8_m_done_7               // interior M block -> mask stays -1
s_sub_u32 s22, s8, 32                              // validRows = validM_wave - 32
s_cselect_b32 s22, 0, s22                          // clamp to 0
s_lshl_b32 s22, s22, 2                             // validRows * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_7:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_7               // interior N block -> mask unchanged
s_and_b32 s22, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_7               // partialN==0 -> full 16-col block
s_lshl_b32 s22, 1, s22                             // 1 << partialN
s_sub_u32 s22, s22, 1                              // (1 << partialN) - 1
s_lshl_b32 s23, s22, 16                            // replicate to hi16
s_or_b32 s22, s22, s23                             // N mask word = lo16 | hi16
s_and_b32 s20, s20, s22                            // mask_lo &= N mask
s_and_b32 s21, s21, s22                            // mask_hi &= N mask
label_align8_n_full_7:
label_align8_n_done_7:
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[10:11], v12, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // orphan tt0=2 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_3:  /// after paired/fallback store tt0=3
label_subtile_skip_store_N1_end:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End_1                            // jump to end
label_GW_B1_FD0_VW4_GSU1_NonEdgeEnd:
label_GW_B1_FD0_VW4_GSU1_Then:
// edge store (deferred)
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B1_FD0_VW4_Then_Deferred, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_3             // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred
label_ThenDeferredDir_3:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred
/* ============================================================ */
/*  Edge store B1 FD0 VW4 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B1_FD0_VW4_Then_Deferred_Return:
// jump to end
s_getpc_b64 s[12:13]                               // addr of next instr
s_add_i32 s8, label_GW_End_1, 4                    // target branch offset
s_cmp_ge_i32 s8, 0                                 // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_3       // jump when positive
s_abs_i32 s8, s8                                   // abs offset
s_sub_u32 s12, s12, s8                             // sub target branch offset
s_subb_u32 s13, s13, 0                             // sub high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End_1
label_ThenDeferredReturnDir_3:
s_add_u32 s12, s12, s8                             // add target branch offset
s_addc_u32 s13, s13, 0                             // add high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End_1
label_GW_B1_FD0_VW4_GSU1_Else:
label_GW_B1_FD0_VW1_GSU1_Else:
label_GW_B1_FD0_VW1_GSU1_Then:
// edge store (deferred)
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B1_FD0_VW1_Then_Deferred, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_2             // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred
label_ThenDeferredDir_2:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred
/* ============================================================ */
/*  Edge store B1 FD0 VW1 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B1_FD0_VW1_Then_Deferred_Return:
// jump to end
s_getpc_b64 s[12:13]                               // addr of next instr
s_add_i32 s8, label_GW_End_1, 4                    // target branch offset
s_cmp_ge_i32 s8, 0                                 // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_2       // jump when positive
s_abs_i32 s8, s8                                   // abs offset
s_sub_u32 s12, s12, s8                             // sub target branch offset
s_subb_u32 s13, s13, 0                             // sub high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End_1
label_ThenDeferredReturnDir_2:
s_add_u32 s12, s12, s8                             // add target branch offset
s_addc_u32 s13, s13, 0                             // add high and carry
s_setpc_b64 s[12:13]                               // branch to label_GW_End_1
label_GW_End_1:
// persistent loop done, skip deferred blocks
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_KernelEnd, 4                  // target branch offset
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_KernelEnd
/* ############################################################ */
/* ############################################################ */
/* ## */
/* ##  DEFERRED BLOCKS START */
/* ##  The following code blocks have been moved here from their */
/* ##  original inline positions to keep the optimized NonEdge */
/* ##  beta=0 store path close to the main loop. */
/* ##  Each block is reached via unconditional branch from its */
/* ##  original label stub and returns via branch-back. */
/* ## */
/* ############################################################ */
/* ############################################################ */
label_GW_B0_FD0_VW1_Then_Deferred:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=8 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1); (0,0,0,2:vw1); (0,0,0,3:vw1); (0,1,0,0:vw1); (0,1,0,1:vw1); (0,1,0,2:vw1); (0,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v24, v5, v1, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v24, v8, v24, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v25, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v25, v8, v25, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v26, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v8, v26, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v27, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v28, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v8, v28, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,1) */
v_add_co_u32 v6, vcc, v1, 17                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v29, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v29, v8, v29, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,2) */
v_add_co_u32 v6, vcc, v1, 18                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v30, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v30, v8, v30, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,3) */
v_add_co_u32 v6, vcc, v1, 19                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v31, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v31, v8, v31, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+13], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+14], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+16], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+17], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+18], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+19], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3), (0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, 2), (0, 1, 0, 3)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v24, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v17, v25, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v18, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v19, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v20, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v21, v29, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v22, v30, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v23, v31, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,2,0,0:vw1); (0,2,0,1:vw1); (0,2,0,2:vw1); (0,2,0,3:vw1); (0,3,0,0:vw1); (0,3,0,1:vw1); (0,3,0,2:vw1); (0,3,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v24, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v24, v8, v24, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,1) */
v_add_co_u32 v6, vcc, v1, 33                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v25, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v25, v8, v25, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,2) */
v_add_co_u32 v6, vcc, v1, 34                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v26, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v8, v26, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,3) */
v_add_co_u32 v6, vcc, v1, 35                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v27, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v28, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v8, v28, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,1) */
v_add_co_u32 v6, vcc, v1, 49                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v29, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v29, v8, v29, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,2) */
v_add_co_u32 v6, vcc, v1, 50                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v30, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v30, v8, v30, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,3) */
v_add_co_u32 v6, vcc, v1, 51                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v31, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v31, v8, v31, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc8            // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+13], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+14], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+15], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+16], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+17], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+18], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+19], acc15          // copy acc to vreg[15]

/* rC *= alpha batchElements=[(0, 2, 0, 0), (0, 2, 0, 1), (0, 2, 0, 2), (0, 2, 0, 3), (0, 3, 0, 0), (0, 3, 0, 1), (0, 3, 0, 2), (0, 3, 0, 3)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v24, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v17, v25, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v18, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v19, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v20, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v21, v29, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v22, v30, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v23, v31, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1); (1,0,0,2:vw1); (1,0,0,3:vw1); (1,1,0,0:vw1); (1,1,0,1:vw1); (1,1,0,2:vw1); (1,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s20, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s20                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s20, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s20                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v24, v5, v1, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v24, v8, v24, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v25, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v25, v8, v25, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v26, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v8, v26, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v27, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v28, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v8, v28, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,1) */
v_add_co_u32 v6, vcc, v1, 17                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v29, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v29, v8, v29, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,2) */
v_add_co_u32 v6, vcc, v1, 18                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v30, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v30, v8, v30, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,3) */
v_add_co_u32 v6, vcc, v1, 19                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v31, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v31, v8, v31, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc16           // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+13], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+14], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+15], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+16], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+17], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+18], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+19], acc23          // copy acc to vreg[23]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 0, 2), (1, 0, 0, 3), (1, 1, 0, 0), (1, 1, 0, 1), (1, 1, 0, 2), (1, 1, 0, 3)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v24, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v17, v25, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v18, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v19, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v20, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v21, v29, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v22, v30, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v23, v31, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,2,0,0:vw1); (1,2,0,1:vw1); (1,2,0,2:vw1); (1,2,0,3:vw1); (1,3,0,0:vw1); (1,3,0,1:vw1); (1,3,0,2:vw1); (1,3,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v24, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v24, v8, v24, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,1) */
v_add_co_u32 v6, vcc, v1, 33                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v25, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v25, v8, v25, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,2) */
v_add_co_u32 v6, vcc, v1, 34                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v26, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v8, v26, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,3) */
v_add_co_u32 v6, vcc, v1, 35                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v27, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v28, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v8, v28, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,1) */
v_add_co_u32 v6, vcc, v1, 49                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v29, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v29, v8, v29, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,2) */
v_add_co_u32 v6, vcc, v1, 50                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v30, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v30, v8, v30, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,3) */
v_add_co_u32 v6, vcc, v1, 51                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v31, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v31, v8, v31, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc24           // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+13], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+14], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+15], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+16], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+17], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+18], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+19], acc31          // copy acc to vreg[31]

/* rC *= alpha batchElements=[(1, 2, 0, 0), (1, 2, 0, 1), (1, 2, 0, 2), (1, 2, 0, 3), (1, 3, 0, 0), (1, 3, 0, 1), (1, 3, 0, 2), (1, 3, 0, 3)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v24, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v17, v25, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v18, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v19, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v20, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v21, v29, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v22, v30, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v23, v31, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B0_FD0_VW1_Then_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir             // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return
label_DeferredReturnDir:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return
label_GW_B0_FD0_VW4_Then_Deferred:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=8 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (0,2,0,0:vw4); (0,3,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (1,2,0,0:vw4); (1,3,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v9, v5, v1, 2                       // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v9, v8, v9, s[24:25]                 // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v17, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v17, v8, v17, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v18, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v18, v8, v18, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v19, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v19, v8, v19, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s20, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s20                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s20, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s20                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v52, v5, v1, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v8, v52, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v53, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v53, v8, v53, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v54, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v54, v8, v54, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v55, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v8, v55, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+24], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+25], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+26], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+27], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+28], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+29], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+30], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+31], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+32], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+33], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+34], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+35], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+36], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+37], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+38], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+39], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+40], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+41], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+42], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+43], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+44], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+45], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+46], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+47], acc31          // copy acc to vreg[31]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (0, 2, 0, 0), (0, 3, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (1, 2, 0, 0), (1, 3, 0, 0)] */

/* apply mask, calc new C and issue writes */
buffer_store_dwordx4 v[20:23], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[24:27], v17, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[28:31], v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[32:35], v19, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[36:39], v52, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[40:43], v53, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[44:47], v54, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[48:51], v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B0_FD0_VW4_Then_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_1           // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return
label_DeferredReturnDir_1:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return
label_GW_B1_FD0_VW1_Then_Deferred:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=8 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1); (0,0,0,2:vw1); (0,0,0,3:vw1); (0,1,0,0:vw1); (0,1,0,1:vw1); (0,1,0,2:vw1); (0,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v27, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v24, v27, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v28, v1, s20
v_lshlrev_b32 v28, 0x2, v28                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v25, v28 offset:0                      // load Bias
ds_read_b32 v26, v28 offset:256                    // load scaleAlpha
v_add_lshl_u32 v27, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v32, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v32, v8, v32, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v29, v32, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v33, v6, s20
v_lshlrev_b32 v33, 0x2, v33                        // Bias address scaled by BPE
ds_read_b32 v30, v33 offset:0                      // load Bias
ds_read_b32 v31, v33 offset:256                    // load scaleAlpha
v_add_lshl_u32 v32, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v32, v8, v32, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v37, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v8, v37, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v34, v37, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v38, v6, s20
v_lshlrev_b32 v38, 0x2, v38                        // Bias address scaled by BPE
ds_read_b32 v35, v38 offset:0                      // load Bias
ds_read_b32 v36, v38 offset:256                    // load scaleAlpha
v_add_lshl_u32 v37, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v8, v37, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v42, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v39, v42, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v43, v6, s20
v_lshlrev_b32 v43, 0x2, v43                        // Bias address scaled by BPE
ds_read_b32 v40, v43 offset:0                      // load Bias
ds_read_b32 v41, v43 offset:256                    // load scaleAlpha
v_add_lshl_u32 v42, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v47, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v8, v47, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v44, v47, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v48, v6, s20
v_lshlrev_b32 v48, 0x2, v48                        // Bias address scaled by BPE
ds_read_b32 v45, v48 offset:0                      // load Bias
ds_read_b32 v46, v48 offset:256                    // load scaleAlpha
v_add_lshl_u32 v47, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v8, v47, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,1) */
v_add_co_u32 v6, vcc, v1, 17                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v52, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v8, v52, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v49, v52, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v53, v6, s20
v_lshlrev_b32 v53, 0x2, v53                        // Bias address scaled by BPE
ds_read_b32 v50, v53 offset:0                      // load Bias
ds_read_b32 v51, v53 offset:256                    // load scaleAlpha
v_add_lshl_u32 v52, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v8, v52, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,2) */
v_add_co_u32 v6, vcc, v1, 18                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v57, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v57, v8, v57, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v54, v57, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v58, v6, s20
v_lshlrev_b32 v58, 0x2, v58                        // Bias address scaled by BPE
ds_read_b32 v55, v58 offset:0                      // load Bias
ds_read_b32 v56, v58 offset:256                    // load scaleAlpha
v_add_lshl_u32 v57, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v57, v8, v57, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,3) */
v_add_co_u32 v6, vcc, v1, 19                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v62, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v62, v8, v62, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v59, v62, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v63, v6, s20
v_lshlrev_b32 v63, 0x2, v63                        // Bias address scaled by BPE
ds_read_b32 v60, v63 offset:0                      // load Bias
ds_read_b32 v61, v63 offset:256                    // load scaleAlpha
v_add_lshl_u32 v62, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v62, v8, v62, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+13], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+14], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+16], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+17], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+18], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+19], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3), (0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, 2), (0, 1, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+13], s[sgprAlpha], v[vgprValuC+13] // *= alpha
v_pk_mul_f32 v[vgprValuC+14:vgprValuC+14+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+14:vgprValuC+14+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v26, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+5], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+5], v25, v[vgprValuC+5]      // C += bias
v_cvt_pk_bf16_f32 v9, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v9, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+13], v31, v[vgprValuC+13]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+13], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+13], v30, v[vgprValuC+13]    // C += bias
v_cvt_pk_bf16_f32 v17, v[vgprValuC+13], v[vgprValuC+13] // convert C to bf16 in gwvw==1
buffer_store_short v17, v32, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+14], v36, v[vgprValuC+14]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v34 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+14], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+14], v35, v[vgprValuC+14]    // C += bias
v_cvt_pk_bf16_f32 v18, v[vgprValuC+14], v[vgprValuC+14] // convert C to bf16 in gwvw==1
buffer_store_short v18, v37, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+15], v41, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v39 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v40, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+16], v46, v[vgprValuC+16]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v44 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+16], v45, v[vgprValuC+16]    // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+16] // convert C to bf16 in gwvw==1
buffer_store_short v20, v47, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+17], v51, v[vgprValuC+17]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v49 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+17], v50, v[vgprValuC+17]    // C += bias
v_cvt_pk_bf16_f32 v21, v[vgprValuC+17], v[vgprValuC+17] // convert C to bf16 in gwvw==1
buffer_store_short v21, v52, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+18], v56, v[vgprValuC+18]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v54 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+18], v55, v[vgprValuC+18]    // C += bias
v_cvt_pk_bf16_f32 v22, v[vgprValuC+18], v[vgprValuC+18] // convert C to bf16 in gwvw==1
buffer_store_short v22, v57, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v61, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v59 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+19], v60, v[vgprValuC+19]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v23, v62, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,2,0,0:vw1); (0,2,0,1:vw1); (0,2,0,2:vw1); (0,2,0,3:vw1); (0,3,0,0:vw1); (0,3,0,1:vw1); (0,3,0,2:vw1); (0,3,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v27, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v24, v27, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v28, v6, s20
v_lshlrev_b32 v28, 0x2, v28                        // Bias address scaled by BPE
ds_read_b32 v25, v28 offset:0                      // load Bias
ds_read_b32 v26, v28 offset:256                    // load scaleAlpha
v_add_lshl_u32 v27, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,1) */
v_add_co_u32 v6, vcc, v1, 33                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v32, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v32, v8, v32, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v29, v32, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v33, v6, s20
v_lshlrev_b32 v33, 0x2, v33                        // Bias address scaled by BPE
ds_read_b32 v30, v33 offset:0                      // load Bias
ds_read_b32 v31, v33 offset:256                    // load scaleAlpha
v_add_lshl_u32 v32, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v32, v8, v32, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,2) */
v_add_co_u32 v6, vcc, v1, 34                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v37, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v8, v37, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v34, v37, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v38, v6, s20
v_lshlrev_b32 v38, 0x2, v38                        // Bias address scaled by BPE
ds_read_b32 v35, v38 offset:0                      // load Bias
ds_read_b32 v36, v38 offset:256                    // load scaleAlpha
v_add_lshl_u32 v37, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v8, v37, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,3) */
v_add_co_u32 v6, vcc, v1, 35                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v42, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v39, v42, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v43, v6, s20
v_lshlrev_b32 v43, 0x2, v43                        // Bias address scaled by BPE
ds_read_b32 v40, v43 offset:0                      // load Bias
ds_read_b32 v41, v43 offset:256                    // load scaleAlpha
v_add_lshl_u32 v42, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v47, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v8, v47, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v44, v47, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v48, v6, s20
v_lshlrev_b32 v48, 0x2, v48                        // Bias address scaled by BPE
ds_read_b32 v45, v48 offset:0                      // load Bias
ds_read_b32 v46, v48 offset:256                    // load scaleAlpha
v_add_lshl_u32 v47, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v8, v47, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,1) */
v_add_co_u32 v6, vcc, v1, 49                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v52, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v8, v52, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v49, v52, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v53, v6, s20
v_lshlrev_b32 v53, 0x2, v53                        // Bias address scaled by BPE
ds_read_b32 v50, v53 offset:0                      // load Bias
ds_read_b32 v51, v53 offset:256                    // load scaleAlpha
v_add_lshl_u32 v52, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v8, v52, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,2) */
v_add_co_u32 v6, vcc, v1, 50                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v57, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v57, v8, v57, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v54, v57, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v58, v6, s20
v_lshlrev_b32 v58, 0x2, v58                        // Bias address scaled by BPE
ds_read_b32 v55, v58 offset:0                      // load Bias
ds_read_b32 v56, v58 offset:256                    // load scaleAlpha
v_add_lshl_u32 v57, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v57, v8, v57, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,3) */
v_add_co_u32 v6, vcc, v1, 51                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v62, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v62, v8, v62, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v59, v62, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v63, v6, s20
v_lshlrev_b32 v63, 0x2, v63                        // Bias address scaled by BPE
ds_read_b32 v60, v63 offset:0                      // load Bias
ds_read_b32 v61, v63 offset:256                    // load scaleAlpha
v_add_lshl_u32 v62, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v62, v8, v62, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc8            // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+13], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+14], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+15], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+16], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+17], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+18], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+19], acc15          // copy acc to vreg[15]

/* rC *= alpha batchElements=[(0, 2, 0, 0), (0, 2, 0, 1), (0, 2, 0, 2), (0, 2, 0, 3), (0, 3, 0, 0), (0, 3, 0, 1), (0, 3, 0, 2), (0, 3, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+13], s[sgprAlpha], v[vgprValuC+13] // *= alpha
v_pk_mul_f32 v[vgprValuC+14:vgprValuC+14+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+14:vgprValuC+14+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v26, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+5], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+5], v25, v[vgprValuC+5]      // C += bias
v_cvt_pk_bf16_f32 v9, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v9, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+13], v31, v[vgprValuC+13]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+13], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+13], v30, v[vgprValuC+13]    // C += bias
v_cvt_pk_bf16_f32 v17, v[vgprValuC+13], v[vgprValuC+13] // convert C to bf16 in gwvw==1
buffer_store_short v17, v32, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+14], v36, v[vgprValuC+14]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v34 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+14], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+14], v35, v[vgprValuC+14]    // C += bias
v_cvt_pk_bf16_f32 v18, v[vgprValuC+14], v[vgprValuC+14] // convert C to bf16 in gwvw==1
buffer_store_short v18, v37, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+15], v41, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v39 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v40, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+16], v46, v[vgprValuC+16]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v44 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+16], v45, v[vgprValuC+16]    // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+16] // convert C to bf16 in gwvw==1
buffer_store_short v20, v47, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+17], v51, v[vgprValuC+17]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v49 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+17], v50, v[vgprValuC+17]    // C += bias
v_cvt_pk_bf16_f32 v21, v[vgprValuC+17], v[vgprValuC+17] // convert C to bf16 in gwvw==1
buffer_store_short v21, v52, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+18], v56, v[vgprValuC+18]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v54 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+18], v55, v[vgprValuC+18]    // C += bias
v_cvt_pk_bf16_f32 v22, v[vgprValuC+18], v[vgprValuC+18] // convert C to bf16 in gwvw==1
buffer_store_short v22, v57, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v61, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v59 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+19], v60, v[vgprValuC+19]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v23, v62, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1); (1,0,0,2:vw1); (1,0,0,3:vw1); (1,1,0,0:vw1); (1,1,0,1:vw1); (1,1,0,2:vw1); (1,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s20, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s20                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s20, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s20                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v27, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v24, v27, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v28, v1, s20
v_lshlrev_b32 v28, 0x2, v28                        // Bias address scaled by BPE
ds_read_b32 v25, v28 offset:0                      // load Bias
ds_read_b32 v26, v28 offset:256                    // load scaleAlpha
v_add_lshl_u32 v27, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v32, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v32, v8, v32, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v29, v32, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v33, v6, s20
v_lshlrev_b32 v33, 0x2, v33                        // Bias address scaled by BPE
ds_read_b32 v30, v33 offset:0                      // load Bias
ds_read_b32 v31, v33 offset:256                    // load scaleAlpha
v_add_lshl_u32 v32, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v32, v8, v32, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v37, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v8, v37, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v34, v37, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v38, v6, s20
v_lshlrev_b32 v38, 0x2, v38                        // Bias address scaled by BPE
ds_read_b32 v35, v38 offset:0                      // load Bias
ds_read_b32 v36, v38 offset:256                    // load scaleAlpha
v_add_lshl_u32 v37, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v8, v37, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v42, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v39, v42, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v43, v6, s20
v_lshlrev_b32 v43, 0x2, v43                        // Bias address scaled by BPE
ds_read_b32 v40, v43 offset:0                      // load Bias
ds_read_b32 v41, v43 offset:256                    // load scaleAlpha
v_add_lshl_u32 v42, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v47, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v8, v47, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v44, v47, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v48, v6, s20
v_lshlrev_b32 v48, 0x2, v48                        // Bias address scaled by BPE
ds_read_b32 v45, v48 offset:0                      // load Bias
ds_read_b32 v46, v48 offset:256                    // load scaleAlpha
v_add_lshl_u32 v47, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v8, v47, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,1) */
v_add_co_u32 v6, vcc, v1, 17                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v52, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v8, v52, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v49, v52, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v53, v6, s20
v_lshlrev_b32 v53, 0x2, v53                        // Bias address scaled by BPE
ds_read_b32 v50, v53 offset:0                      // load Bias
ds_read_b32 v51, v53 offset:256                    // load scaleAlpha
v_add_lshl_u32 v52, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v8, v52, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,2) */
v_add_co_u32 v6, vcc, v1, 18                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v57, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v57, v8, v57, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v54, v57, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v58, v6, s20
v_lshlrev_b32 v58, 0x2, v58                        // Bias address scaled by BPE
ds_read_b32 v55, v58 offset:0                      // load Bias
ds_read_b32 v56, v58 offset:256                    // load scaleAlpha
v_add_lshl_u32 v57, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v57, v8, v57, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,3) */
v_add_co_u32 v6, vcc, v1, 19                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v62, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v62, v8, v62, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v59, v62, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v63, v6, s20
v_lshlrev_b32 v63, 0x2, v63                        // Bias address scaled by BPE
ds_read_b32 v60, v63 offset:0                      // load Bias
ds_read_b32 v61, v63 offset:256                    // load scaleAlpha
v_add_lshl_u32 v62, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v62, v8, v62, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc16           // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+13], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+14], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+15], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+16], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+17], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+18], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+19], acc23          // copy acc to vreg[23]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 0, 2), (1, 0, 0, 3), (1, 1, 0, 0), (1, 1, 0, 1), (1, 1, 0, 2), (1, 1, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+13], s[sgprAlpha], v[vgprValuC+13] // *= alpha
v_pk_mul_f32 v[vgprValuC+14:vgprValuC+14+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+14:vgprValuC+14+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v26, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+5], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+5], v25, v[vgprValuC+5]      // C += bias
v_cvt_pk_bf16_f32 v9, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v9, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+13], v31, v[vgprValuC+13]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+13], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+13], v30, v[vgprValuC+13]    // C += bias
v_cvt_pk_bf16_f32 v17, v[vgprValuC+13], v[vgprValuC+13] // convert C to bf16 in gwvw==1
buffer_store_short v17, v32, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+14], v36, v[vgprValuC+14]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v34 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+14], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+14], v35, v[vgprValuC+14]    // C += bias
v_cvt_pk_bf16_f32 v18, v[vgprValuC+14], v[vgprValuC+14] // convert C to bf16 in gwvw==1
buffer_store_short v18, v37, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+15], v41, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v39 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v40, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+16], v46, v[vgprValuC+16]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v44 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+16], v45, v[vgprValuC+16]    // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+16] // convert C to bf16 in gwvw==1
buffer_store_short v20, v47, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+17], v51, v[vgprValuC+17]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v49 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+17], v50, v[vgprValuC+17]    // C += bias
v_cvt_pk_bf16_f32 v21, v[vgprValuC+17], v[vgprValuC+17] // convert C to bf16 in gwvw==1
buffer_store_short v21, v52, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+18], v56, v[vgprValuC+18]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v54 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+18], v55, v[vgprValuC+18]    // C += bias
v_cvt_pk_bf16_f32 v22, v[vgprValuC+18], v[vgprValuC+18] // convert C to bf16 in gwvw==1
buffer_store_short v22, v57, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v61, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v59 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+19], v60, v[vgprValuC+19]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v23, v62, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,2,0,0:vw1); (1,2,0,1:vw1); (1,2,0,2:vw1); (1,2,0,3:vw1); (1,3,0,0:vw1); (1,3,0,1:vw1); (1,3,0,2:vw1); (1,3,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v27, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v24, v27, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v28, v6, s20
v_lshlrev_b32 v28, 0x2, v28                        // Bias address scaled by BPE
ds_read_b32 v25, v28 offset:0                      // load Bias
ds_read_b32 v26, v28 offset:256                    // load scaleAlpha
v_add_lshl_u32 v27, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v8, v27, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,1) */
v_add_co_u32 v6, vcc, v1, 33                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v32, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v32, v8, v32, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v29, v32, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v33, v6, s20
v_lshlrev_b32 v33, 0x2, v33                        // Bias address scaled by BPE
ds_read_b32 v30, v33 offset:0                      // load Bias
ds_read_b32 v31, v33 offset:256                    // load scaleAlpha
v_add_lshl_u32 v32, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v32, v8, v32, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,2) */
v_add_co_u32 v6, vcc, v1, 34                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v37, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v8, v37, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v34, v37, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v38, v6, s20
v_lshlrev_b32 v38, 0x2, v38                        // Bias address scaled by BPE
ds_read_b32 v35, v38 offset:0                      // load Bias
ds_read_b32 v36, v38 offset:256                    // load scaleAlpha
v_add_lshl_u32 v37, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v8, v37, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,3) */
v_add_co_u32 v6, vcc, v1, 35                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v42, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v39, v42, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v43, v6, s20
v_lshlrev_b32 v43, 0x2, v43                        // Bias address scaled by BPE
ds_read_b32 v40, v43 offset:0                      // load Bias
ds_read_b32 v41, v43 offset:256                    // load scaleAlpha
v_add_lshl_u32 v42, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v47, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v8, v47, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v44, v47, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v48, v6, s20
v_lshlrev_b32 v48, 0x2, v48                        // Bias address scaled by BPE
ds_read_b32 v45, v48 offset:0                      // load Bias
ds_read_b32 v46, v48 offset:256                    // load scaleAlpha
v_add_lshl_u32 v47, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v8, v47, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,1) */
v_add_co_u32 v6, vcc, v1, 49                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v52, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v8, v52, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v49, v52, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v53, v6, s20
v_lshlrev_b32 v53, 0x2, v53                        // Bias address scaled by BPE
ds_read_b32 v50, v53 offset:0                      // load Bias
ds_read_b32 v51, v53 offset:256                    // load scaleAlpha
v_add_lshl_u32 v52, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v8, v52, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,2) */
v_add_co_u32 v6, vcc, v1, 50                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v57, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v57, v8, v57, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v54, v57, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v58, v6, s20
v_lshlrev_b32 v58, 0x2, v58                        // Bias address scaled by BPE
ds_read_b32 v55, v58 offset:0                      // load Bias
ds_read_b32 v56, v58 offset:256                    // load scaleAlpha
v_add_lshl_u32 v57, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v57, v8, v57, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,3) */
v_add_co_u32 v6, vcc, v1, 51                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v62, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v62, v8, v62, s[24:25]               // LDC clip if OOB. offset
buffer_load_short_d16 v59, v62, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v63, v6, s20
v_lshlrev_b32 v63, 0x2, v63                        // Bias address scaled by BPE
ds_read_b32 v60, v63 offset:0                      // load Bias
ds_read_b32 v61, v63 offset:256                    // load scaleAlpha
v_add_lshl_u32 v62, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v62, v8, v62, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc24           // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+13], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+14], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+15], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+16], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+17], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+18], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+19], acc31          // copy acc to vreg[31]

/* rC *= alpha batchElements=[(1, 2, 0, 0), (1, 2, 0, 1), (1, 2, 0, 2), (1, 2, 0, 3), (1, 3, 0, 0), (1, 3, 0, 1), (1, 3, 0, 2), (1, 3, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+13], s[sgprAlpha], v[vgprValuC+13] // *= alpha
v_pk_mul_f32 v[vgprValuC+14:vgprValuC+14+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+14:vgprValuC+14+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v26, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+5], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+5], v25, v[vgprValuC+5]      // C += bias
v_cvt_pk_bf16_f32 v9, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v9, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+13], v31, v[vgprValuC+13]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+13], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+13], v30, v[vgprValuC+13]    // C += bias
v_cvt_pk_bf16_f32 v17, v[vgprValuC+13], v[vgprValuC+13] // convert C to bf16 in gwvw==1
buffer_store_short v17, v32, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+14], v36, v[vgprValuC+14]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v34 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+14], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+14], v35, v[vgprValuC+14]    // C += bias
v_cvt_pk_bf16_f32 v18, v[vgprValuC+14], v[vgprValuC+14] // convert C to bf16 in gwvw==1
buffer_store_short v18, v37, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+15], v41, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v39 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v40, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+16], v46, v[vgprValuC+16]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v44 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+16], v45, v[vgprValuC+16]    // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+16] // convert C to bf16 in gwvw==1
buffer_store_short v20, v47, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+17], v51, v[vgprValuC+17]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v49 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+17], v50, v[vgprValuC+17]    // C += bias
v_cvt_pk_bf16_f32 v21, v[vgprValuC+17], v[vgprValuC+17] // convert C to bf16 in gwvw==1
buffer_store_short v21, v52, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+18], v56, v[vgprValuC+18]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v54 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+18], v55, v[vgprValuC+18]    // C += bias
v_cvt_pk_bf16_f32 v22, v[vgprValuC+18], v[vgprValuC+18] // convert C to bf16 in gwvw==1
buffer_store_short v22, v57, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v61, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v59 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+19], v60, v[vgprValuC+19]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v23, v62, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B1_FD0_VW1_Then_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_2           // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred_Return
label_DeferredReturnDir_2:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred_Return
label_GW_B1_FD0_VW4_Then_Deferred:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (0,2,0,0:vw4); (0,3,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v9, v3, v1, 1                       // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v9, v8, v9, s[24:25]                 // LDC clip if OOB. offset
buffer_load_dwordx2 v[18:19], v9, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v17, v1, s20
v_lshlrev_b32 v17, 0x2, v17                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[36:39], v17 offset:0                // load Bias
ds_read_b128 v[40:43], v17 offset:256              // load scaleAlpha
v_add_lshl_u32 v9, v5, v1, 1                       // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v9, v8, v9, s[24:25]                 // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v46, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v8, v46, s[24:25]               // LDC clip if OOB. offset
buffer_load_dwordx2 v[44:45], v46, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v47, v6, s20
v_lshlrev_b32 v47, 0x2, v47                        // Bias address scaled by BPE
ds_read_b128 v[48:51], v47 offset:0                // load Bias
ds_read_b128 v[52:55], v47 offset:256              // load scaleAlpha
v_add_lshl_u32 v46, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v8, v46, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v58, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v58, v8, v58, s[24:25]               // LDC clip if OOB. offset
buffer_load_dwordx2 v[56:57], v58, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v59, v6, s20
v_lshlrev_b32 v59, 0x2, v59                        // Bias address scaled by BPE
ds_read_b128 v[60:63], v59 offset:0                // load Bias
ds_read_b128 v[64:67], v59 offset:256              // load scaleAlpha
v_add_lshl_u32 v58, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v58, v8, v58, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v70, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v8, v70, s[24:25]               // LDC clip if OOB. offset
buffer_load_dwordx2 v[68:69], v70, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v71, v6, s20
v_lshlrev_b32 v71, 0x2, v71                        // Bias address scaled by BPE
ds_read_b128 v[72:75], v71 offset:0                // load Bias
ds_read_b128 v[76:79], v71 offset:256              // load scaleAlpha
v_add_lshl_u32 v70, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v8, v70, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+24], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+25], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+26], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+27], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+28], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+29], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+30], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+31], acc15          // copy acc to vreg[15]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (0, 2, 0, 0), (0, 3, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+28:vgprValuC+28+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+30:vgprValuC+30+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[40:41], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(40)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[42:43], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(40)(2)
v_cvt_f32_bf16 v6, v18 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v18 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[36:37], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[38:39], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[52:53], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(52)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[54:55], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(52)(2)
v_cvt_f32_bf16 v6, v44 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v44 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v45 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v45 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[48:49], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[50:51], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v46, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[64:65], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[66:67], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_cvt_f32_bf16 v6, v56 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v56 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v57 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v57 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[60:61], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[62:63], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_cvt_pk_bf16_f32 v28, v[vgprValuC+24], v[vgprValuC+25] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v29, v[vgprValuC+26], v[vgprValuC+27] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[28:29], v58, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], v[76:77], v[vgprValuC+28:vgprValuC+28+1] // *= ScaleAlphaVecVMulPK(76)(0)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], v[78:79], v[vgprValuC+30:vgprValuC+30+1] // *= ScaleAlphaVecVMulPK(76)(2)
v_cvt_f32_bf16 v6, v68 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+28], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v68 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+29], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v69 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+30], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v69 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+31], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+28:vgprValuC+28+1], v[72:73], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[vgprValuC+30:vgprValuC+30+1], v[74:75], v[vgprValuC+30:vgprValuC+30+1] // C += bias
v_cvt_pk_bf16_f32 v32, v[vgprValuC+28], v[vgprValuC+29] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v33, v[vgprValuC+30], v[vgprValuC+31] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[32:33], v70, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw4); (1,1,0,0:vw4); (1,2,0,0:vw4); (1,3,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s20, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s20                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s20, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s20                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v9, v3, v1, 1                       // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v9, v8, v9, s[24:25]                 // LDC clip if OOB. offset
buffer_load_dwordx2 v[18:19], v9, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v17, v1, s20
v_lshlrev_b32 v17, 0x2, v17                        // Bias address scaled by BPE
ds_read_b128 v[36:39], v17 offset:0                // load Bias
ds_read_b128 v[40:43], v17 offset:256              // load scaleAlpha
v_add_lshl_u32 v9, v5, v1, 1                       // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v9, v8, v9, s[24:25]                 // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v46, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v8, v46, s[24:25]               // LDC clip if OOB. offset
buffer_load_dwordx2 v[44:45], v46, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v47, v6, s20
v_lshlrev_b32 v47, 0x2, v47                        // Bias address scaled by BPE
ds_read_b128 v[48:51], v47 offset:0                // load Bias
ds_read_b128 v[52:55], v47 offset:256              // load scaleAlpha
v_add_lshl_u32 v46, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v8, v46, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v58, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v58, v8, v58, s[24:25]               // LDC clip if OOB. offset
buffer_load_dwordx2 v[56:57], v58, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v59, v6, s20
v_lshlrev_b32 v59, 0x2, v59                        // Bias address scaled by BPE
ds_read_b128 v[60:63], v59 offset:0                // load Bias
ds_read_b128 v[64:67], v59 offset:256              // load scaleAlpha
v_add_lshl_u32 v58, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v58, v8, v58, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v70, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v8, v70, s[24:25]               // LDC clip if OOB. offset
buffer_load_dwordx2 v[68:69], v70, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v71, v6, s20
v_lshlrev_b32 v71, 0x2, v71                        // Bias address scaled by BPE
ds_read_b128 v[72:75], v71 offset:0                // load Bias
ds_read_b128 v[76:79], v71 offset:256              // load scaleAlpha
v_add_lshl_u32 v70, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v8, v70, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+17], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+18], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+19], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+20], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+21], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+22], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+23], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+24], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+25], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+26], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+27], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+28], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+29], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+30], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+31], acc31          // copy acc to vreg[31]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 1, 0, 0), (1, 2, 0, 0), (1, 3, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+28:vgprValuC+28+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+30:vgprValuC+30+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[40:41], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(40)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[42:43], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(40)(2)
v_cvt_f32_bf16 v6, v18 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v18 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[36:37], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[38:39], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[52:53], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(52)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[54:55], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(52)(2)
v_cvt_f32_bf16 v6, v44 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v44 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v45 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v45 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[48:49], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[50:51], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v46, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[64:65], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[66:67], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_cvt_f32_bf16 v6, v56 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v56 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v57 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v57 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[60:61], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[62:63], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_cvt_pk_bf16_f32 v28, v[vgprValuC+24], v[vgprValuC+25] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v29, v[vgprValuC+26], v[vgprValuC+27] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[28:29], v58, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], v[76:77], v[vgprValuC+28:vgprValuC+28+1] // *= ScaleAlphaVecVMulPK(76)(0)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], v[78:79], v[vgprValuC+30:vgprValuC+30+1] // *= ScaleAlphaVecVMulPK(76)(2)
v_cvt_f32_bf16 v6, v68 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+28], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v68 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+29], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v69 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+30], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v69 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+31], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+28:vgprValuC+28+1], v[72:73], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[vgprValuC+30:vgprValuC+30+1], v[74:75], v[vgprValuC+30:vgprValuC+30+1] // C += bias
v_cvt_pk_bf16_f32 v32, v[vgprValuC+28], v[vgprValuC+29] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v33, v[vgprValuC+30], v[vgprValuC+31] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[32:33], v70, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B1_FD0_VW4_Then_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_3           // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred_Return
label_DeferredReturnDir_3:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred_Return
label_GW_B0_FD0_VW1_Then_Deferred_1:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=8 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1); (0,0,0,2:vw1); (0,0,0,3:vw1); (0,1,0,0:vw1); (0,1,0,1:vw1); (0,1,0,2:vw1); (0,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v1, s20
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v8, v26, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v31, v6, s20
v_lshlrev_b32 v31, 0x2, v31                        // Bias address scaled by BPE
ds_read_b32 v28, v31 offset:0                      // load Bias
ds_read_b32 v29, v31 offset:256                    // load scaleAlpha
v_add_lshl_u32 v30, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v30, v8, v30, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v35, v6, s20
v_lshlrev_b32 v35, 0x2, v35                        // Bias address scaled by BPE
ds_read_b32 v32, v35 offset:0                      // load Bias
ds_read_b32 v33, v35 offset:256                    // load scaleAlpha
v_add_lshl_u32 v34, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v34, v8, v34, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v39, v6, s20
v_lshlrev_b32 v39, 0x2, v39                        // Bias address scaled by BPE
ds_read_b32 v36, v39 offset:0                      // load Bias
ds_read_b32 v37, v39 offset:256                    // load scaleAlpha
v_add_lshl_u32 v38, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v38, v8, v38, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v43, v6, s20
v_lshlrev_b32 v43, 0x2, v43                        // Bias address scaled by BPE
ds_read_b32 v40, v43 offset:0                      // load Bias
ds_read_b32 v41, v43 offset:256                    // load scaleAlpha
v_add_lshl_u32 v42, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,1) */
v_add_co_u32 v6, vcc, v1, 17                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v47, v6, s20
v_lshlrev_b32 v47, 0x2, v47                        // Bias address scaled by BPE
ds_read_b32 v44, v47 offset:0                      // load Bias
ds_read_b32 v45, v47 offset:256                    // load scaleAlpha
v_add_lshl_u32 v46, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v8, v46, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,2) */
v_add_co_u32 v6, vcc, v1, 18                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v51, v6, s20
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:256                    // load scaleAlpha
v_add_lshl_u32 v50, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v8, v50, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,3) */
v_add_co_u32 v6, vcc, v1, 19                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v55, v6, s20
v_lshlrev_b32 v55, 0x2, v55                        // Bias address scaled by BPE
ds_read_b32 v52, v55 offset:0                      // load Bias
ds_read_b32 v53, v55 offset:256                    // load scaleAlpha
v_add_lshl_u32 v54, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v54, v8, v54, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+13], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+14], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+16], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+17], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+18], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+19], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3), (0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, 2), (0, 1, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+13], s[sgprAlpha], v[vgprValuC+13] // *= alpha
v_pk_mul_f32 v[vgprValuC+14:vgprValuC+14+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+14:vgprValuC+14+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v25, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+5], v24, v[vgprValuC+5]      // C += bias
v_cvt_pk_bf16_f32 v9, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v9, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+13], v29, v[vgprValuC+13]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+13], v28, v[vgprValuC+13]    // C += bias
v_cvt_pk_bf16_f32 v17, v[vgprValuC+13], v[vgprValuC+13] // convert C to bf16 in gwvw==1
buffer_store_short v17, v30, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+14], v33, v[vgprValuC+14]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+14], v32, v[vgprValuC+14]    // C += bias
v_cvt_pk_bf16_f32 v18, v[vgprValuC+14], v[vgprValuC+14] // convert C to bf16 in gwvw==1
buffer_store_short v18, v34, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+15], v37, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v36, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v38, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+16], v41, v[vgprValuC+16]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+16], v40, v[vgprValuC+16]    // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+16] // convert C to bf16 in gwvw==1
buffer_store_short v20, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+17], v45, v[vgprValuC+17]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+17], v44, v[vgprValuC+17]    // C += bias
v_cvt_pk_bf16_f32 v21, v[vgprValuC+17], v[vgprValuC+17] // convert C to bf16 in gwvw==1
buffer_store_short v21, v46, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+18], v49, v[vgprValuC+18]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+18], v48, v[vgprValuC+18]    // C += bias
v_cvt_pk_bf16_f32 v22, v[vgprValuC+18], v[vgprValuC+18] // convert C to bf16 in gwvw==1
buffer_store_short v22, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v53, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+19], v52, v[vgprValuC+19]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v23, v54, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,2,0,0:vw1); (0,2,0,1:vw1); (0,2,0,2:vw1); (0,2,0,3:vw1); (0,3,0,0:vw1); (0,3,0,1:vw1); (0,3,0,2:vw1); (0,3,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s20
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v8, v26, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,1) */
v_add_co_u32 v6, vcc, v1, 33                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v31, v6, s20
v_lshlrev_b32 v31, 0x2, v31                        // Bias address scaled by BPE
ds_read_b32 v28, v31 offset:0                      // load Bias
ds_read_b32 v29, v31 offset:256                    // load scaleAlpha
v_add_lshl_u32 v30, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v30, v8, v30, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,2) */
v_add_co_u32 v6, vcc, v1, 34                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v35, v6, s20
v_lshlrev_b32 v35, 0x2, v35                        // Bias address scaled by BPE
ds_read_b32 v32, v35 offset:0                      // load Bias
ds_read_b32 v33, v35 offset:256                    // load scaleAlpha
v_add_lshl_u32 v34, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v34, v8, v34, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,3) */
v_add_co_u32 v6, vcc, v1, 35                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v39, v6, s20
v_lshlrev_b32 v39, 0x2, v39                        // Bias address scaled by BPE
ds_read_b32 v36, v39 offset:0                      // load Bias
ds_read_b32 v37, v39 offset:256                    // load scaleAlpha
v_add_lshl_u32 v38, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v38, v8, v38, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v43, v6, s20
v_lshlrev_b32 v43, 0x2, v43                        // Bias address scaled by BPE
ds_read_b32 v40, v43 offset:0                      // load Bias
ds_read_b32 v41, v43 offset:256                    // load scaleAlpha
v_add_lshl_u32 v42, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,1) */
v_add_co_u32 v6, vcc, v1, 49                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v47, v6, s20
v_lshlrev_b32 v47, 0x2, v47                        // Bias address scaled by BPE
ds_read_b32 v44, v47 offset:0                      // load Bias
ds_read_b32 v45, v47 offset:256                    // load scaleAlpha
v_add_lshl_u32 v46, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v8, v46, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,2) */
v_add_co_u32 v6, vcc, v1, 50                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v51, v6, s20
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:256                    // load scaleAlpha
v_add_lshl_u32 v50, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v8, v50, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,3) */
v_add_co_u32 v6, vcc, v1, 51                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v55, v6, s20
v_lshlrev_b32 v55, 0x2, v55                        // Bias address scaled by BPE
ds_read_b32 v52, v55 offset:0                      // load Bias
ds_read_b32 v53, v55 offset:256                    // load scaleAlpha
v_add_lshl_u32 v54, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v54, v8, v54, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc8            // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+13], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+14], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+15], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+16], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+17], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+18], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+19], acc15          // copy acc to vreg[15]

/* rC *= alpha batchElements=[(0, 2, 0, 0), (0, 2, 0, 1), (0, 2, 0, 2), (0, 2, 0, 3), (0, 3, 0, 0), (0, 3, 0, 1), (0, 3, 0, 2), (0, 3, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+13], s[sgprAlpha], v[vgprValuC+13] // *= alpha
v_pk_mul_f32 v[vgprValuC+14:vgprValuC+14+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+14:vgprValuC+14+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v25, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+5], v24, v[vgprValuC+5]      // C += bias
v_cvt_pk_bf16_f32 v9, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v9, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+13], v29, v[vgprValuC+13]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+13], v28, v[vgprValuC+13]    // C += bias
v_cvt_pk_bf16_f32 v17, v[vgprValuC+13], v[vgprValuC+13] // convert C to bf16 in gwvw==1
buffer_store_short v17, v30, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+14], v33, v[vgprValuC+14]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+14], v32, v[vgprValuC+14]    // C += bias
v_cvt_pk_bf16_f32 v18, v[vgprValuC+14], v[vgprValuC+14] // convert C to bf16 in gwvw==1
buffer_store_short v18, v34, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+15], v37, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v36, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v38, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+16], v41, v[vgprValuC+16]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+16], v40, v[vgprValuC+16]    // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+16] // convert C to bf16 in gwvw==1
buffer_store_short v20, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+17], v45, v[vgprValuC+17]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+17], v44, v[vgprValuC+17]    // C += bias
v_cvt_pk_bf16_f32 v21, v[vgprValuC+17], v[vgprValuC+17] // convert C to bf16 in gwvw==1
buffer_store_short v21, v46, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+18], v49, v[vgprValuC+18]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+18], v48, v[vgprValuC+18]    // C += bias
v_cvt_pk_bf16_f32 v22, v[vgprValuC+18], v[vgprValuC+18] // convert C to bf16 in gwvw==1
buffer_store_short v22, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v53, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+19], v52, v[vgprValuC+19]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v23, v54, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1); (1,0,0,2:vw1); (1,0,0,3:vw1); (1,1,0,0:vw1); (1,1,0,1:vw1); (1,1,0,2:vw1); (1,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s20, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s20                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s20, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s20                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v1, s20
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v8, v26, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v31, v6, s20
v_lshlrev_b32 v31, 0x2, v31                        // Bias address scaled by BPE
ds_read_b32 v28, v31 offset:0                      // load Bias
ds_read_b32 v29, v31 offset:256                    // load scaleAlpha
v_add_lshl_u32 v30, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v30, v8, v30, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v35, v6, s20
v_lshlrev_b32 v35, 0x2, v35                        // Bias address scaled by BPE
ds_read_b32 v32, v35 offset:0                      // load Bias
ds_read_b32 v33, v35 offset:256                    // load scaleAlpha
v_add_lshl_u32 v34, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v34, v8, v34, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v39, v6, s20
v_lshlrev_b32 v39, 0x2, v39                        // Bias address scaled by BPE
ds_read_b32 v36, v39 offset:0                      // load Bias
ds_read_b32 v37, v39 offset:256                    // load scaleAlpha
v_add_lshl_u32 v38, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v38, v8, v38, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v43, v6, s20
v_lshlrev_b32 v43, 0x2, v43                        // Bias address scaled by BPE
ds_read_b32 v40, v43 offset:0                      // load Bias
ds_read_b32 v41, v43 offset:256                    // load scaleAlpha
v_add_lshl_u32 v42, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,1) */
v_add_co_u32 v6, vcc, v1, 17                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v47, v6, s20
v_lshlrev_b32 v47, 0x2, v47                        // Bias address scaled by BPE
ds_read_b32 v44, v47 offset:0                      // load Bias
ds_read_b32 v45, v47 offset:256                    // load scaleAlpha
v_add_lshl_u32 v46, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v8, v46, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,2) */
v_add_co_u32 v6, vcc, v1, 18                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v51, v6, s20
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:256                    // load scaleAlpha
v_add_lshl_u32 v50, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v8, v50, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,3) */
v_add_co_u32 v6, vcc, v1, 19                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v55, v6, s20
v_lshlrev_b32 v55, 0x2, v55                        // Bias address scaled by BPE
ds_read_b32 v52, v55 offset:0                      // load Bias
ds_read_b32 v53, v55 offset:256                    // load scaleAlpha
v_add_lshl_u32 v54, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v54, v8, v54, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc16           // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+13], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+14], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+15], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+16], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+17], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+18], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+19], acc23          // copy acc to vreg[23]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 0, 2), (1, 0, 0, 3), (1, 1, 0, 0), (1, 1, 0, 1), (1, 1, 0, 2), (1, 1, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+13], s[sgprAlpha], v[vgprValuC+13] // *= alpha
v_pk_mul_f32 v[vgprValuC+14:vgprValuC+14+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+14:vgprValuC+14+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v25, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+5], v24, v[vgprValuC+5]      // C += bias
v_cvt_pk_bf16_f32 v9, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v9, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+13], v29, v[vgprValuC+13]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+13], v28, v[vgprValuC+13]    // C += bias
v_cvt_pk_bf16_f32 v17, v[vgprValuC+13], v[vgprValuC+13] // convert C to bf16 in gwvw==1
buffer_store_short v17, v30, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+14], v33, v[vgprValuC+14]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+14], v32, v[vgprValuC+14]    // C += bias
v_cvt_pk_bf16_f32 v18, v[vgprValuC+14], v[vgprValuC+14] // convert C to bf16 in gwvw==1
buffer_store_short v18, v34, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+15], v37, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v36, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v38, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+16], v41, v[vgprValuC+16]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+16], v40, v[vgprValuC+16]    // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+16] // convert C to bf16 in gwvw==1
buffer_store_short v20, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+17], v45, v[vgprValuC+17]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+17], v44, v[vgprValuC+17]    // C += bias
v_cvt_pk_bf16_f32 v21, v[vgprValuC+17], v[vgprValuC+17] // convert C to bf16 in gwvw==1
buffer_store_short v21, v46, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+18], v49, v[vgprValuC+18]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+18], v48, v[vgprValuC+18]    // C += bias
v_cvt_pk_bf16_f32 v22, v[vgprValuC+18], v[vgprValuC+18] // convert C to bf16 in gwvw==1
buffer_store_short v22, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v53, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+19], v52, v[vgprValuC+19]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v23, v54, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,2,0,0:vw1); (1,2,0,1:vw1); (1,2,0,2:vw1); (1,2,0,3:vw1); (1,3,0,0:vw1); (1,3,0,1:vw1); (1,3,0,2:vw1); (1,3,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s20
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v8, v26, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,1) */
v_add_co_u32 v6, vcc, v1, 33                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v31, v6, s20
v_lshlrev_b32 v31, 0x2, v31                        // Bias address scaled by BPE
ds_read_b32 v28, v31 offset:0                      // load Bias
ds_read_b32 v29, v31 offset:256                    // load scaleAlpha
v_add_lshl_u32 v30, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v30, v8, v30, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,2) */
v_add_co_u32 v6, vcc, v1, 34                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v35, v6, s20
v_lshlrev_b32 v35, 0x2, v35                        // Bias address scaled by BPE
ds_read_b32 v32, v35 offset:0                      // load Bias
ds_read_b32 v33, v35 offset:256                    // load scaleAlpha
v_add_lshl_u32 v34, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v34, v8, v34, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,3) */
v_add_co_u32 v6, vcc, v1, 35                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v39, v6, s20
v_lshlrev_b32 v39, 0x2, v39                        // Bias address scaled by BPE
ds_read_b32 v36, v39 offset:0                      // load Bias
ds_read_b32 v37, v39 offset:256                    // load scaleAlpha
v_add_lshl_u32 v38, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v38, v8, v38, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v43, v6, s20
v_lshlrev_b32 v43, 0x2, v43                        // Bias address scaled by BPE
ds_read_b32 v40, v43 offset:0                      // load Bias
ds_read_b32 v41, v43 offset:256                    // load scaleAlpha
v_add_lshl_u32 v42, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v8, v42, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,1) */
v_add_co_u32 v6, vcc, v1, 49                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v47, v6, s20
v_lshlrev_b32 v47, 0x2, v47                        // Bias address scaled by BPE
ds_read_b32 v44, v47 offset:0                      // load Bias
ds_read_b32 v45, v47 offset:256                    // load scaleAlpha
v_add_lshl_u32 v46, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v8, v46, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,2) */
v_add_co_u32 v6, vcc, v1, 50                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v51, v6, s20
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:256                    // load scaleAlpha
v_add_lshl_u32 v50, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v8, v50, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,3) */
v_add_co_u32 v6, vcc, v1, 51                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v55, v6, s20
v_lshlrev_b32 v55, 0x2, v55                        // Bias address scaled by BPE
ds_read_b32 v52, v55 offset:0                      // load Bias
ds_read_b32 v53, v55 offset:256                    // load scaleAlpha
v_add_lshl_u32 v54, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v54, v8, v54, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc24           // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+13], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+14], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+15], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+16], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+17], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+18], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+19], acc31          // copy acc to vreg[31]

/* rC *= alpha batchElements=[(1, 2, 0, 0), (1, 2, 0, 1), (1, 2, 0, 2), (1, 2, 0, 3), (1, 3, 0, 0), (1, 3, 0, 1), (1, 3, 0, 2), (1, 3, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+13], s[sgprAlpha], v[vgprValuC+13] // *= alpha
v_pk_mul_f32 v[vgprValuC+14:vgprValuC+14+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+14:vgprValuC+14+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v25, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+5], v24, v[vgprValuC+5]      // C += bias
v_cvt_pk_bf16_f32 v9, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v9, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+13], v29, v[vgprValuC+13]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+13], v28, v[vgprValuC+13]    // C += bias
v_cvt_pk_bf16_f32 v17, v[vgprValuC+13], v[vgprValuC+13] // convert C to bf16 in gwvw==1
buffer_store_short v17, v30, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+14], v33, v[vgprValuC+14]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+14], v32, v[vgprValuC+14]    // C += bias
v_cvt_pk_bf16_f32 v18, v[vgprValuC+14], v[vgprValuC+14] // convert C to bf16 in gwvw==1
buffer_store_short v18, v34, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+15], v37, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v36, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v38, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+16], v41, v[vgprValuC+16]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+16], v40, v[vgprValuC+16]    // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+16] // convert C to bf16 in gwvw==1
buffer_store_short v20, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+17], v45, v[vgprValuC+17]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+17], v44, v[vgprValuC+17]    // C += bias
v_cvt_pk_bf16_f32 v21, v[vgprValuC+17], v[vgprValuC+17] // convert C to bf16 in gwvw==1
buffer_store_short v21, v46, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+18], v49, v[vgprValuC+18]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+18], v48, v[vgprValuC+18]    // C += bias
v_cvt_pk_bf16_f32 v22, v[vgprValuC+18], v[vgprValuC+18] // convert C to bf16 in gwvw==1
buffer_store_short v22, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v53, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+19], v52, v[vgprValuC+19]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v23, v54, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B0_FD0_VW1_Then_Deferred_Return_1, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_4           // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return_1
label_DeferredReturnDir_4:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return_1
label_GW_B0_FD0_VW4_Then_Deferred_1:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=8 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (0,2,0,0:vw4); (0,3,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (1,2,0,0:vw4); (1,3,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v17, v1, s20
v_lshlrev_b32 v17, 0x2, v17                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[52:55], v17 offset:0                // load Bias
ds_read_b128 v[56:59], v17 offset:256              // load scaleAlpha
v_add_lshl_u32 v9, v5, v1, 1                       // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v9, v8, v9, s[24:25]                 // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v6, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
ds_read_b128 v[60:63], v19 offset:0                // load Bias
ds_read_b128 v[64:67], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v18, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v18, v8, v18, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v77, v6, s20
v_lshlrev_b32 v77, 0x2, v77                        // Bias address scaled by BPE
ds_read_b128 v[68:71], v77 offset:0                // load Bias
ds_read_b128 v[72:75], v77 offset:256              // load scaleAlpha
v_add_lshl_u32 v76, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v76, v8, v76, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v79, v6, s20
v_lshlrev_b32 v79, 0x2, v79                        // Bias address scaled by BPE
ds_read_b128 v[80:83], v79 offset:0                // load Bias
ds_read_b128 v[84:87], v79 offset:256              // load scaleAlpha
v_add_lshl_u32 v78, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v78, v8, v78, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s20, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s20                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s20, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s20                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v89, v1, s20
v_lshlrev_b32 v89, 0x2, v89                        // Bias address scaled by BPE
v_add_lshl_u32 v88, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v88, v8, v88, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v6, vcc, v1, 16                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v91, v6, s20
v_lshlrev_b32 v91, 0x2, v91                        // Bias address scaled by BPE
v_add_lshl_u32 v90, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v90, v8, v90, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,2,0) */
v_add_co_u32 v6, vcc, v1, 32                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v93, v6, s20
v_lshlrev_b32 v93, 0x2, v93                        // Bias address scaled by BPE
v_add_lshl_u32 v92, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v92, v8, v92, s[24:25]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,3,0) */
v_add_co_u32 v6, vcc, v1, 48                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 64, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v95, v6, s20
v_lshlrev_b32 v95, 0x2, v95                        // Bias address scaled by BPE
v_add_lshl_u32 v94, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v94, v8, v94, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+24], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+25], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+26], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+27], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+28], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+29], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+30], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+31], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+32], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+33], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+34], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+35], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+36], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+37], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+38], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+39], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+40], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+41], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+42], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+43], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+44], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+45], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+46], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+47], acc31          // copy acc to vreg[31]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (0, 2, 0, 0), (0, 3, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (1, 2, 0, 0), (1, 3, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+28:vgprValuC+28+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+30:vgprValuC+30+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+32:vgprValuC+32+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+32:vgprValuC+32+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+34:vgprValuC+34+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+34:vgprValuC+34+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+36:vgprValuC+36+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+36:vgprValuC+36+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+38:vgprValuC+38+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+38:vgprValuC+38+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+40:vgprValuC+40+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+40:vgprValuC+40+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+42:vgprValuC+42+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+42:vgprValuC+42+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+44:vgprValuC+44+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+44:vgprValuC+44+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+46:vgprValuC+46+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+46:vgprValuC+46+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v11, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v12, 0x7fff0000                          // fp32 Nan
v_mov_b32 v13, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[56:57], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(56)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[58:59], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(56)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[52:53], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[54:55], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[64:65], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[66:67], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[60:61], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[62:63], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[72:73], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(72)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[74:75], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(72)(2)
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[68:69], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[70:71], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_cvt_pk_bf16_f32 v28, v[vgprValuC+24], v[vgprValuC+25] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v29, v[vgprValuC+26], v[vgprValuC+27] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[28:29], v76, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], v[84:85], v[vgprValuC+28:vgprValuC+28+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], v[86:87], v[vgprValuC+30:vgprValuC+30+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_pk_add_f32 v[vgprValuC+28:vgprValuC+28+1], v[80:81], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[vgprValuC+30:vgprValuC+30+1], v[82:83], v[vgprValuC+30:vgprValuC+30+1] // C += bias
v_cvt_pk_bf16_f32 v32, v[vgprValuC+28], v[vgprValuC+29] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v33, v[vgprValuC+30], v[vgprValuC+31] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[32:33], v78, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+32:vgprValuC+32+1], v[56:57], v[vgprValuC+32:vgprValuC+32+1] // *= ScaleAlphaVecVMulPK(56)(0)
v_pk_mul_f32 v[vgprValuC+34:vgprValuC+34+1], v[58:59], v[vgprValuC+34:vgprValuC+34+1] // *= ScaleAlphaVecVMulPK(56)(2)
v_pk_add_f32 v[vgprValuC+32:vgprValuC+32+1], v[52:53], v[vgprValuC+32:vgprValuC+32+1] // C += bias
v_pk_add_f32 v[vgprValuC+34:vgprValuC+34+1], v[54:55], v[vgprValuC+34:vgprValuC+34+1] // C += bias
v_cvt_pk_bf16_f32 v36, v[vgprValuC+32], v[vgprValuC+33] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v37, v[vgprValuC+34], v[vgprValuC+35] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[36:37], v88, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+36:vgprValuC+36+1], v[64:65], v[vgprValuC+36:vgprValuC+36+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+38:vgprValuC+38+1], v[66:67], v[vgprValuC+38:vgprValuC+38+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_pk_add_f32 v[vgprValuC+36:vgprValuC+36+1], v[60:61], v[vgprValuC+36:vgprValuC+36+1] // C += bias
v_pk_add_f32 v[vgprValuC+38:vgprValuC+38+1], v[62:63], v[vgprValuC+38:vgprValuC+38+1] // C += bias
v_cvt_pk_bf16_f32 v40, v[vgprValuC+36], v[vgprValuC+37] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v41, v[vgprValuC+38], v[vgprValuC+39] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[40:41], v90, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+40:vgprValuC+40+1], v[72:73], v[vgprValuC+40:vgprValuC+40+1] // *= ScaleAlphaVecVMulPK(72)(0)
v_pk_mul_f32 v[vgprValuC+42:vgprValuC+42+1], v[74:75], v[vgprValuC+42:vgprValuC+42+1] // *= ScaleAlphaVecVMulPK(72)(2)
v_pk_add_f32 v[vgprValuC+40:vgprValuC+40+1], v[68:69], v[vgprValuC+40:vgprValuC+40+1] // C += bias
v_pk_add_f32 v[vgprValuC+42:vgprValuC+42+1], v[70:71], v[vgprValuC+42:vgprValuC+42+1] // C += bias
v_cvt_pk_bf16_f32 v44, v[vgprValuC+40], v[vgprValuC+41] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v45, v[vgprValuC+42], v[vgprValuC+43] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[44:45], v92, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+44:vgprValuC+44+1], v[84:85], v[vgprValuC+44:vgprValuC+44+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+46:vgprValuC+46+1], v[86:87], v[vgprValuC+46:vgprValuC+46+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_pk_add_f32 v[vgprValuC+44:vgprValuC+44+1], v[80:81], v[vgprValuC+44:vgprValuC+44+1] // C += bias
v_pk_add_f32 v[vgprValuC+46:vgprValuC+46+1], v[82:83], v[vgprValuC+46:vgprValuC+46+1] // C += bias
v_cvt_pk_bf16_f32 v48, v[vgprValuC+44], v[vgprValuC+45] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v49, v[vgprValuC+46], v[vgprValuC+47] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[48:49], v94, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[20:21]                               // addr of next instr
s_add_i32 s22, label_GW_B0_FD0_VW4_Then_Deferred_Return_1, 4 // target branch offset
s_cmp_ge_i32 s22, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_5           // jump when positive
s_abs_i32 s22, s22                                 // abs offset
s_sub_u32 s20, s20, s22                            // sub target branch offset
s_subb_u32 s21, s21, 0                             // sub high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_1
label_DeferredReturnDir_5:
s_add_u32 s20, s20, s22                            // add target branch offset
s_addc_u32 s21, s21, 0                             // add high and carry
s_setpc_b64 s[20:21]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_1
label_KernelEnd:
s_endpgm                                           // Kernel End
label_ASM_End:  /// The end of the kernel
