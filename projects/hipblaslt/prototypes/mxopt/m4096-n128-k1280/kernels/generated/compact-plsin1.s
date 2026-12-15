
/******************************************/
/* Begin Kernel                           */
/******************************************/
.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.protected Cijk_Alik_Bljk_F8BS_MXAE8B32x32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT32x64x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM32_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV1_MIWT1_4_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGFU1_MGKPL1_MGLR1_MGPE1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG32_4_1_WGMXCC1_WQS0
.globl Cijk_Alik_Bljk_F8BS_MXAE8B32x32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT32x64x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM32_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV1_MIWT1_4_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGFU1_MGKPL1_MGLR1_MGPE1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG32_4_1_WGMXCC1_WQS0
.p2align 8
.type Cijk_Alik_Bljk_F8BS_MXAE8B32x32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT32x64x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM32_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV1_MIWT1_4_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGFU1_MGKPL1_MGLR1_MGPE1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG32_4_1_WGMXCC1_WQS0,@function
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel Cijk_Alik_Bljk_F8BS_MXAE8B32x32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT32x64x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM32_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV1_MIWT1_4_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGFU1_MGKPL1_MGLR1_MGPE1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG32_4_1_WGMXCC1_WQS0
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_accum_offset 256 // accvgpr offset
  .amdhsa_next_free_vgpr 256 // vgprs
  .amdhsa_next_free_sgpr 102 // sgprs
  .amdhsa_group_segment_fixed_size 145408 // lds bytes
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
/* Num VGPR   =256 */
/* Num AccVGPR=0 */
/* Num SGPR   =102 */

/******************************************/
/* Optimizations and Config:              */
/******************************************/
/* ThreadTile= 4 x 4 */
/* SubGroup= 8 x 16 */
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
  - .name: Cijk_Alik_Bljk_F8BS_MXAE8B32x32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT32x64x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM32_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV1_MIWT1_4_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGFU1_MGKPL1_MGLR1_MGPE1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG32_4_1_WGMXCC1_WQS0
    .symbol: 'Cijk_Alik_Bljk_F8BS_MXAE8B32x32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT32x64x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM32_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV1_MIWT1_4_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGFU1_MGKPL1_MGLR1_MGPE1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG32_4_1_WGMXCC1_WQS0.kd'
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
      - .name:            AddressFlags
        .size:            8
        .offset:          96
        .value_kind:      global_buffer
        .value_type:      bf16
        .address_space:   generic
      - .name:            ItersPerTile
        .size:            4
        .offset:          104
        .value_kind:      by_value
        .value_type:      u32
      - .name:            MagicNumberItersPerTile
        .size:            4
        .offset:          108
        .value_kind:      by_value
        .value_type:      u32
      - .name:            MagicShiftItersPerTile
        .size:            4
        .offset:          112
        .value_kind:      by_value
        .value_type:      u32
      - .name:            SKItersPerWG
        .size:            4
        .offset:          116
        .value_kind:      by_value
        .value_type:      u32
      - .name:            skGrid
        .size:            4
        .offset:          120
        .value_kind:      by_value
        .value_type:      u32
      - .name:            skTiles
        .size:            4
        .offset:          124
        .value_kind:      by_value
        .value_type:      u32
      - .name:            alpha
        .size:            4
        .offset:          128
        .value_kind:      by_value
        .value_type:      f32
      - .name:            beta
        .size:            4
        .offset:          132
        .value_kind:      by_value
        .value_type:      f32
      - .name:            AddressWS
        .size:            8
        .offset:          136
        .value_kind:      global_buffer
        .value_type:      f32
        .address_space:   generic
      - .name:            D
        .size:            8
        .offset:          144
        .value_kind:      global_buffer
        .value_type:      bf16
        .address_space:   generic
      - .name:            C
        .size:            8
        .offset:          152
        .value_kind:      global_buffer
        .value_type:      bf16
        .address_space:   generic
      - .name:            strideD0
        .size:            4
        .offset:          160
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideD1
        .size:            4
        .offset:          164
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideC0
        .size:            4
        .offset:          168
        .value_kind:      by_value
        .value_type:      u32
      - .name:            strideC1
        .size:            4
        .offset:          172
        .value_kind:      by_value
        .value_type:      u32
      - .name:            AddressScaleA
        .size:            8
        .offset:          176
        .value_kind:      global_buffer
        .value_type:      f32
        .address_space:   generic
      - .name:            AddressScaleB
        .size:            8
        .offset:          184
        .value_kind:      global_buffer
        .value_type:      f32
        .address_space:   generic
      - .name:            AddressScaleAlphaVec
        .size:            8
        .offset:          192
        .value_kind:      global_buffer
        .value_type:      f32
        .address_space:   generic
      - .name:            bias
        .size:            8
        .offset:          200
        .value_kind:      global_buffer
        .value_type:      void
        .address_space:   generic
      - .name:            biasType
        .size:            4
        .offset:          208
        .value_kind:      by_value
        .value_type:      u32
      - .name:            StrideBias
        .size:            4
        .offset:          212
        .value_kind:      by_value
        .value_type:      u32
      - .name:            batchOffsetD
        .size:            8
        .offset:          216
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetC
        .size:            8
        .offset:          224
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetA
        .size:            8
        .offset:          232
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetB
        .size:            8
        .offset:          240
        .value_kind:      by_value
        .value_type:      u64
    .group_segment_fixed_size:   145408
    .kernarg_segment_align:      8
    .kernarg_segment_size:       248
    .max_flat_workgroup_size:    128
    .private_segment_fixed_size: 0
    .sgpr_count:                 102
    .sgpr_spill_count:           0
    .vgpr_count:                 256
    .vgpr_spill_count:           0
    .wavefront_size:             64
...
.end_amdgpu_metadata
Cijk_Alik_Bljk_F8BS_MXAE8B32x32_MXBE8B32_BH_Bias_SAB_SAV_UserArgs_MT32x64x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM32_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV1_MIWT1_4_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGFU1_MGKPL1_MGLR1_MGPE1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG32_4_1_WGMXCC1_WQS0:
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
.set sgprStaggerU, 6
.set sgprWGM, 7
.set sgprLoopCounterL, 8
.set sgprOrigLoopCounter, 9
.set sgprPostLoopFusedStore, 10
.set sgprNumWorkGroups0, 11
.set sgprNumWorkGroups1, 12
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
.set sgprAddressFlags, 36
.set sgprItersPerTile, 38
.set sgprMagicNumberItersPerTile, 39
.set sgprMagicShiftItersPerTile, 40
.set sgprSKItersPerWG, 41
.set sgprskGrid, 42
.set sgprskTiles, 43
.set sgprAlpha, 44
.set sgprBeta, 45
.set sgprAddressWS, 46
.set sgprAddressD, 48
.set sgprAddressC, 50
.set sgprStridesD, 52
.set sgprStridesC, 54
.set sgprSrdWS, 56
.set sgprSwapMXSB, 60
.set sgprSwapMXSA, 61
.set sgprSwapB, 62
.set sgprSwapA, 63
.set sgprLocalWriteBaseAddrMXSB, 64
.set sgprLocalWriteBaseAddrMXSA, 65
.set sgprLocalWriteBaseAddrB, 66
.set sgprLocalWriteBaseAddrA, 67
.set sgprStreamKLocalEnd, 68
.set sgprStreamKLocalStart, 69
.set sgprPersistentIterationEnd, 70
.set sgprPersistentIteration, 71

/* MX scale group span (Strides<tc> renamed after the prologue rewrites it) */
.set sgprScaleGroupSpanMXSA, sgprStridesMXSA+0
.set sgprScaleGroupSpanMXSB, sgprStridesMXSB+0

/* StreamK Parallel Reduction Assignments */
.set sgprSkSplit, sgprskTiles+0
.set sgprSkPartialIdx, sgprBeta+0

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

.set MT0, 32
.set MT1, 64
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
.set LdsOneBlockSize, 25152
.set LdsBlockEndSize, 50304

/******************************************/
/* Allocate Resources                     */
/******************************************/
.set sgprMxfp8EarlyA, 72

/* Load num of Gemms */
s_load_dword s56, s[sgprKernArgAddress:sgprKernArgAddress+1], 0

/* Load packed kernel args (StaggerU/GSU) */
s_load_dword s58, s[sgprKernArgAddress:sgprKernArgAddress+1], 4

/* Load WGM data */
s_load_dword s[sgprWGM], s[sgprKernArgAddress:sgprKernArgAddress+1], 8

/* Load num of WGs */
s_load_dword s59, s[sgprKernArgAddress:sgprKernArgAddress+1], 12
s_waitcnt lgkmcnt(0)                               // load args
s_lshr_b32 s57, s56, 0x1e                          // Get arg type
s_and_b32 s56, 0x3fffffff, s56                     // Get nums of gemm
s_cmp_eq_u32 s57, 3                                // Is kernel argType == 3
s_cbranch_scc1 label_Bypass_ArgType3_to_ArgType0_Instance1
s_cmp_eq_u32 s57, 0                                // Is kernel args
s_cbranch_scc0 label_HBMArgs
label_Bypass_ArgType3_to_ArgType0_Instance1:
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], 0x10 // Shift common args
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0

/* Load Kernel Args */
s_load_dwordx16 s[16:31], s[sgprKernArgAddress:sgprKernArgAddress+1], 0 // 0
s_load_dwordx16 s[32:47], s[sgprKernArgAddress:sgprKernArgAddress+1], 64 // 64
s_load_dwordx8 s[48:55], s[sgprKernArgAddress:sgprKernArgAddress+1], 128 // 128
s_waitcnt lgkmcnt(0)                               // preload
s_branch label_LoadArgsEnd
label_HBMArgs:

/* Load address of kernel arguments */
s_load_dwordx2 s[sgprKernArgAddress:sgprKernArgAddress+1], s[sgprKernArgAddress:sgprKernArgAddress+1], 16
s_waitcnt lgkmcnt(0)                               // wait for args to load
label_LoadArgsEnd:
s_branch label_common_kernel_entry

/* pad 35 snops to satisfy 0x100 code size for Preload Backward Compatibility Prologue */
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
s_nop 0
s_nop 0
label_Preload_Offset_Start:
s_mov_b32 s[sgprMxfp8EarlyA], 0
s_cmp_eq_u32 s14, 0
s_cbranch_scc0 label_Mxfp8NativePreloadFallback
s_cmp_eq_u32 s15, 0
s_cbranch_scc0 label_Mxfp8NativePreloadFallback
s_mov_b32 s88, 0
s_xor_b32 s89, s2, 1
s_or_b32 s88, s88, s89
s_xor_b32 s89, s3, 0
s_or_b32 s88, s88, s89
s_xor_b32 s89, s4, 1073807361
s_or_b32 s88, s88, s89
s_xor_b32 s89, s5, 256
s_or_b32 s88, s88, s89
s_xor_b32 s89, s6, 4096
s_or_b32 s88, s88, s89
s_xor_b32 s89, s7, 128
s_or_b32 s88, s88, s89
s_xor_b32 s89, s8, 1
s_or_b32 s88, s88, s89
s_xor_b32 s89, s9, 1280
s_or_b32 s88, s88, s89
s_cmp_eq_u32 s88, 0
s_cbranch_scc0 label_Mxfp8NativePreloadFallback
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], 16
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0

/* Load Kernel Args */
s_load_dword s23, s[sgprKernArgAddress:sgprKernArgAddress+1], 28 // 28
s_load_dwordx16 s[24:39], s[sgprKernArgAddress:sgprKernArgAddress+1], 32 // 32
s_load_dwordx16 s[40:55], s[sgprKernArgAddress:sgprKernArgAddress+1], 96 // 96
s_mov_b64 s[16:17], s[6:7]                         // move preload data to correct sgpr
s_mov_b64 s[18:19], s[8:9]                         // move preload data to correct sgpr
s_mov_b64 s[20:21], s[10:11]                       // move preload data to correct sgpr
s_mov_b32 s22, s12                                 // move preload data to correct sgpr
s_mov_b32 s57, 0
s_mov_b32 s56, 1
s_load_dwordx8 s[88:95], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xa0
s_and_b32 s3, s13, 1
s_lshr_b32 s2, s13, 1
v_mov_b32 v[vgprSerial], v0
s_mul_i32 s101, s2, 40960
s_add_u32 s96, s20, s101
s_addc_u32 s97, s21, 0
s_mov_b32 s98, 40960
s_mov_b32 s99, Srd127_96
v_and_b32 v28, 63, v[vgprSerial]
v_and_b32 v29, 7, v28
v_bfe_u32 v31, v28, 4, 1
v_lshlrev_b32 v31, 2, v31
v_xor_b32 v29, v29, v31
v_lshrrev_b32 v30, 3, v28
v_lshrrev_b32 v31, 6, v[vgprSerial]
s_nop 1                                            // native wave to scalar spacing
v_readfirstlane_b32 s100, v31
s_lshl_b32 s100, s100, 11
v_lshl_add_u32 v30, v31, 4, v30
v_mul_u32_u24 v30, 1280, v30
v_lshl_add_u32 v26, v29, 4, v30
v_and_b32 v31, 4, v29
v_and_b32 v32, 3, v29
v_add_u32 v32, 2, v32
v_and_b32 v32, 3, v32
v_add_u32 v32, v32, v31
v_add_u32 v30, 10240, v30
v_lshl_add_u32 v27, v32, 4, v30
s_mov_b32 s101, 0
s_add_u32 m0, s100, 0
s_nop 0
buffer_load_dwordx4 v26, s[96:99], s101 offen offset:0 nt lds
s_add_u32 m0, s100, 3968
s_nop 0
buffer_load_dwordx4 v26, s[96:99], s101 offen offset:128 nt lds
s_add_u32 m0, s100, 1024
s_nop 0
buffer_load_dwordx4 v27, s[96:99], s101 offen offset:0 nt lds
s_add_u32 m0, s100, 4992
s_nop 0
buffer_load_dwordx4 v27, s[96:99], s101 offen offset:128 nt lds
s_mov_b32 s101, 256
s_add_u32 m0, s100, 28672
s_nop 0
buffer_load_dwordx4 v26, s[96:99], s101 offen offset:0 nt lds
s_add_u32 m0, s100, 32640
s_nop 0
buffer_load_dwordx4 v26, s[96:99], s101 offen offset:128 nt lds
s_add_u32 m0, s100, 29696
s_nop 0
buffer_load_dwordx4 v27, s[96:99], s101 offen offset:0 nt lds
s_add_u32 m0, s100, 33664
s_nop 0
buffer_load_dwordx4 v27, s[96:99], s101 offen offset:128 nt lds
s_mov_b32 s101, 512
s_add_u32 m0, s100, 57344
s_nop 0
buffer_load_dwordx4 v26, s[96:99], s101 offen offset:0 nt lds
s_add_u32 m0, s100, 61312
s_nop 0
buffer_load_dwordx4 v26, s[96:99], s101 offen offset:128 nt lds
s_add_u32 m0, s100, 58368
s_nop 0
buffer_load_dwordx4 v27, s[96:99], s101 offen offset:0 nt lds
s_add_u32 m0, s100, 62336
s_nop 0
buffer_load_dwordx4 v27, s[96:99], s101 offen offset:128 nt lds
s_mov_b32 s[sgprMxfp8EarlyA], 1
s_mov_b32 s[sgprPersistentIterationEnd], s13
s_mov_b32 s[sgprPersistentIteration], s57
s_mov_b32 s[sgprStreamKLocalStart], s56
v_mov_b32 v[vgprSerial], v0
v_lshrrev_b32 v26, 6, v[vgprSerial]
s_nop 1                                            // native VALU to readfirstlane spacing
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrB], v26
s_lshl_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrB], 11
s_lshl_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 10
s_add_u32 s[sgprLocalWriteBaseAddrMXSA], 143360, s[sgprLocalWriteBaseAddrB]
s_add_u32 s[sgprLocalWriteBaseAddrMXSB], 26624, s[sgprLocalWriteBaseAddrB]
s_add_u32 s[sgprLocalWriteBaseAddrB], 8192, s[sgprLocalWriteBaseAddrB]
v_and_b32 v26, 63, v[vgprSerial]
v_and_b32 v27, 7, v26
v_bfe_u32 v28, v26, 4, 1
v_lshlrev_b32 v28, 2, v28
v_xor_b32 v27, v27, v28
v_lshrrev_b32 v29, 3, v26
v_lshrrev_b32 v30, 6, v[vgprSerial]
v_lshl_add_u32 v32, v30, 4, v29
v_mul_u32_u24 v32, 1280, v32
v_lshl_add_u32 v8, v27, 4, v32
v_and_b32 v28, 4, v27
v_and_b32 v31, 3, v27
v_add_u32 v31, 2, v31
v_and_b32 v31, 3, v31
v_add_u32 v31, v31, v28
v_add_u32 v32, 10240, v32
v_lshl_add_u32 v9, v31, 4, v32
v_and_b32 v28, 4, v27
v_and_b32 v31, 1, v30
v_lshlrev_b32 v31, 1, v31
v_and_b32 v27, 3, v27
v_add_u32 v27, v27, v31
v_and_b32 v27, 3, v27
v_add_u32 v27, v27, v28
v_lshl_add_u32 v32, v30, 3, v29
v_mul_u32_u24 v32, 1280, v32
v_lshl_add_u32 v14, v27, 4, v32
s_mov_b32 s13, 20480
s_mov_b32 s14, 40960
s_mov_b32 s15, 61440
s_mov_b32 s[sgprStridesMXSA], 40
v_and_b32 v19, 0, v[vgprSerial]
v_lshrrev_b32 v26, 4, v[vgprSerial]
v_mul_u32_u24 v26, 1280, v26
v_and_b32 v27, 15, v[vgprSerial]
v_lshl_add_u32 v23, v27, 4, v26
v_and_b32 v26, 15, v[vgprSerial]
v_bfe_u32 v27, v[vgprSerial], 4, 2
v_lshrrev_b32 v28, 3, v26
v_lshl_add_u32 v27, v28, 1, v27
v_and_b32 v27, 3, v27
v_bfe_u32 v28, v26, 1, 1
v_lshl_or_b32 v30, v28, 2, v27
v_xor_b32 v31, 4, v30
v_lshlrev_b32 v29, 7, v26
v_lshrrev_b32 v28, 6, v[vgprSerial]
v_lshl_add_u32 v28, v28, 11, v29
v_lshl_add_u32 v10, v30, 4, v28
v_lshl_add_u32 v12, v31, 4, v28
v_add_u32 v29, 8192, v29
v_lshl_add_u32 v15, v30, 4, v29
v_lshl_add_u32 v17, v31, 4, v29
v_and_b32 v26, 63, v[vgprSerial]
v_lshlrev_b32 v27, 2, v26
v_add_u32 v24, 26624, v27
v_lshrrev_b32 v26, 4, v26
v_add_u32 v21, 143360, v26
v_lshrrev_b32 v20, 6, v[vgprSerial]
v_mov_b32 v27, 0x3010301
v_mul_lo_u32 v20, v27, v20
v_add_u32 v20, 0x3020100, v20
s_mov_b32 s13, s[sgprPersistentIterationEnd]
s_mov_b32 s57, s[sgprPersistentIteration]
s_mov_b32 s56, s[sgprStreamKLocalStart]
s_waitcnt lgkmcnt(0)
s_mov_b32 s[sgprPostLoopFusedStore], 0
s_or_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], s88
s_or_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], s89
s_or_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], s90
s_or_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], s91
s_or_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], s92
s_or_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], s93
s_or_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], s94
s_or_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], s95
s_or_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], s[sgprBeta]
s_xor_b32 s89, s[sgprAlpha], 1065353216
s_or_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], s89
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 0
s_cselect_b32 s[sgprPostLoopFusedStore], 1, 0
s_mov_b32 s88, 0
s_xor_b32 s89, s28, 1280
s_or_b32 s88, s88, s89
s_xor_b32 s89, s32, 1280
s_or_b32 s88, s88, s89
s_xor_b32 s89, s52, 4096
s_or_b32 s88, s88, s89
s_xor_b32 s89, s30, 40
s_or_b32 s88, s88, s89
s_xor_b32 s89, s44, 1065353216
s_or_b32 s88, s88, s89
s_cmp_eq_u32 s88, 0
s_cbranch_scc0 label_Mxfp8GeneratedReject
s_cmp_lt_u32 s13, 256
s_cbranch_scc0 label_Mxfp8GeneratedReject
v_mov_b32 v[vgprSerial], v0
v_mov_b32 v1, s38
v_mov_b32 v2, s39
v_mov_b32 v3, s40
v_mov_b32 v4, s41
v_mov_b32 v5, s42
v_mov_b32 v6, s43
v_mov_b32 v7, s13
s_and_b32 s3, s13, 1
s_lshr_b32 s2, s13, 1
s_mov_b32 s13, 20480
s_mov_b32 s14, 40960
s_mov_b32 s15, 61440
s_mov_b32 s4, 0
s_mov_b32 s5, 0
s_mov_b32 s6, 0
s_mov_b32 s7, 1073807361
s_mov_b32 s11, 128
s_mov_b32 s12, 2
s_mov_b32 s69, 0
s_mov_b32 s68, 5
s_mov_b32 s30, 40
s_mov_b32 s34, 1280
s_mul_i32 s70, s13, 5
s_add_u32 s70, s70, 5
s_mov_b32 s71, s70
s_mul_i32 s89, s2, 40960
s_add_u32 s40, s20, s89
s_addc_u32 s41, s21, 0
s_mov_b32 s42, 39936
s_mov_b32 s43, Srd127_96
s_mul_i32 s89, s2, 40
s_add_u32 s80, s22, s89
s_addc_u32 s81, s23, 0
s_mov_b32 s82, 40
s_mov_b32 s83, Srd127_96
s_mul_i32 s89, s3, 81920
s_add_u32 s76, s24, s89
s_addc_u32 s77, s25, 0
s_mov_b32 s78, 80896
s_mov_b32 s79, Srd127_96
s_mul_i32 s89, s3, 2560
s_add_u32 s84, s26, s89
s_addc_u32 s85, s27, 0
s_mov_b32 s86, 2560
s_mov_b32 s87, Srd127_96
v_lshrrev_b32 v27, 6, v[vgprSerial]
s_nop 1
v_readfirstlane_b32 s38, v27
v_and_b32 v26, 63, v[vgprSerial]
v_lshlrev_b32 v26, 2, v26
s_lshl_b32 s39, s38, 8
s_add_u32 m0, s39, 143360
s_nop 0
buffer_load_dword v26, s[80:83], 0 offen offset:0 lds
v_and_b32 v21, 63, v[vgprSerial]
v_lshrrev_b32 v21, 4, v21
v_lshrrev_b32 v26, 6, v[vgprSerial]
v_lshlrev_b32 v26, 8, v26
v_add_u32 v21, v21, v26
v_lshlrev_b32 v26, 3, v26
v_add_u32 v21, 143360, v21
s_mov_b32 s[sgprLoopCounterL], 5
s_mov_b32 s[sgprOrigLoopCounter], 5
s_branch label_Mxfp8ExactPreloop
label_Mxfp8GeneratedReject:
s_waitcnt vmcnt(0)
s_mov_b32 s[sgprMxfp8EarlyA], 0
s_branch label_Preload_LoadArgsEnd
label_Mxfp8NativePreloadFallback:
s_and_b32 s56, 0x3fffffff, s2                      // Get nums of gemm
s_lshr_b32 s57, s2, 0x1e                           // Get arg type
s_mov_b32 s58, s3                                  // Preload internal args
s_cmp_eq_u32 s57, 3                                // Is kernel argType == 3
s_cbranch_scc1 label_Bypass_ArgType3_to_ArgType0_Instance2
s_cmp_eq_u32 s57, 0                                // Is kernel args
s_cbranch_scc0 label_Preload_HBMArgs
label_Bypass_ArgType3_to_ArgType0_Instance2:
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], 0x10 // Shift common args
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0

/* Load Kernel Args */
s_load_dword s23, s[sgprKernArgAddress:sgprKernArgAddress+1], 28 // 28
s_load_dwordx16 s[24:39], s[sgprKernArgAddress:sgprKernArgAddress+1], 32 // 32
s_load_dwordx16 s[40:55], s[sgprKernArgAddress:sgprKernArgAddress+1], 96 // 96
s_mov_b64 s[16:17], s[6:7]                         // move preload data to correct sgpr
s_mov_b64 s[18:19], s[8:9]                         // move preload data to correct sgpr
s_mov_b64 s[20:21], s[10:11]                       // move preload data to correct sgpr
s_mov_b32 s22, s12                                 // move preload data to correct sgpr
s_branch label_Preload_LoadArgsEnd
label_Preload_HBMArgs:
s_mov_b64 s[sgprKernArgAddress:sgprKernArgAddress+1], s[6:7] // Load address of kernel arguments
label_Preload_LoadArgsEnd:
s_mov_b32 s[sgprWGM], s4                           // Preload internal args2
s_mov_b32 s59, s5                                  // Load num of WGs
label_common_kernel_entry:  /// for both preload/non-preload common code
s_mov_b32 s[sgprWorkGroup0+0], s13                 // restore workgroup id
s_mov_b32 s[sgprWorkGroup0+1], s14                 // restore workgroup id
s_mov_b32 s[sgprWorkGroup0+2], s15                 // restore workgroup id
s_and_b32 s[sgprStaggerU], s58, 0xffff0000         // Restore StaggerU related vars
s_lshr_b32 s[sgprStaggerU], s[sgprStaggerU], 0x10
s_mov_b32 s[sgprArgType], s57
s_mov_b32 m0, 0x23800                              // LDS clamp at 145408 bytes
s_nop 0                                            // gfx950 pilot M0 issue spacing
v_mov_b32 v[vgprSerial], v0                        // thread serial id

/* remap workgroup to XCCs */
s_lshr_b32 s78, s[sgprWGM], 0x10                   // Get WGMXCC
s_ff1_i32_b32 s78, s78                             // Get log(WGMXCC)
s_lshr_b32 s79, s[sgprWGM], 0x16                   // Get CU_Count
/* remap WGs if WGMXCC > 1 ( log(WGMXCC) > 0 ) */
s_cmp_gt_i32 s78, 0
s_cbranch_scc0 label_skip_WGMXCC
/* only remap WGs in the range */
s_lshr_b32 s75, s59, s78
s_lshl_b32 s75, s75, s78
s_cmp_ge_u32 s[sgprWorkGroup0], s75
s_cbranch_scc1 label_skip_WGMXCC
s_cmp_eq_u32 s79, 0                                // CU_Count == 0 ?
s_cbranch_scc0 label_XCCG_nonzero
s_lshr_b32 s75, s[sgprWorkGroup0], s78
s_bfm_b32 s76, s78, 0
s_and_b32 s76, s[sgprWorkGroup0], s76
s_lshr_b32 s77, s59, s78
s_mul_i32 s76, s76, s77
s_add_u32 s[sgprWorkGroup0], s75, s76
s_branch label_skip_WGMXCC
label_XCCG_nonzero:
/* temp0 = (wg//CU_Count)*CU_Count */
v_cvt_f64_u32 v[8:9], s79                          // s75 = s[sgprWorkGroup0] / s79
v_rcp_f64 v[8:9], v[8:9]                           // s75 = s[sgprWorkGroup0] / s79
v_cvt_f64_u32 v[10:11], s[sgprWorkGroup0]          // s75 = s[sgprWorkGroup0] / s79
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s75 = s[sgprWorkGroup0] / s79
v_cvt_u32_f64 v8, v[8:9]                           // s75 = s[sgprWorkGroup0] / s79
v_mul_lo_u32 v9, v8, s79                           // s75 = s[sgprWorkGroup0] / s79
v_sub_u32 v10, s[sgprWorkGroup0], v9               // s75 = s[sgprWorkGroup0] / s79
v_cmpx_ge_u32 exec, v10, s79                       // s75 = s[sgprWorkGroup0] / s79
v_add_u32 v8, v8, 1                                // s75 = s[sgprWorkGroup0] / s79
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v9, v8, s79                           // s75 = s[sgprWorkGroup0] / s79
v_sub_u32 v10, s[sgprWorkGroup0], v9               // s75 = s[sgprWorkGroup0] / s79
v_readfirstlane_b32 s75, v8                        // quotient
v_readfirstlane_b32 s76, v10                       // remainder
s_mul_i32 s75, s75, s79
/* temp1 = (wg%CU_Count)//WGMXCC */
s_lshr_b32 s76, s76, s78
/* temp0 = temp0 + temp1 */
s_add_u32 s75, s75, s76
/* temp1 = (wg%WGMXCC) * ((WGs - (WGs//CU_Count) * CU_Count) if (wg > (WGs//CU_Count) * CU_Count) else CU_Count)//WGMXCC */
v_cvt_f64_u32 v[8:9], s79                          // s76 = s59 / s79
v_rcp_f64 v[8:9], v[8:9]                           // s76 = s59 / s79
v_cvt_f64_u32 v[10:11], s59                        // s76 = s59 / s79
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s76 = s59 / s79
v_cvt_u32_f64 v8, v[8:9]                           // s76 = s59 / s79
v_mul_lo_u32 v9, v8, s79                           // s76 = s59 / s79
v_sub_u32 v10, s59, v9                             // s76 = s59 / s79
v_cmpx_ge_u32 exec, v10, s79                       // s76 = s59 / s79
v_add_u32 v8, v8, 1                                // s76 = s59 / s79
s_mov_b64 exec, -1                                 // Reset exec
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s76, v8                        // quotient
s_mul_i32 s76, s76, s79
s_sub_u32 s77, s59, s76
s_cmp_gt_u32 s[sgprWorkGroup0], s76
s_cselect_b32 s76, s77, s79
s_lshr_b32 s76, s76, s78
s_bfm_b32 s77, s78, 0
s_and_b32 s77, s[sgprWorkGroup0], s77
s_mul_i32 s76, s76, s77
/* WorkGroup0 = temp0 + temp1 */
s_add_u32 s[sgprWorkGroup0], s75, s76
label_skip_WGMXCC:  /// skip WGMXCC if no enough WGs to remap
s_cmp_eq_u32 s57, 3
s_cbranch_scc1 label_ArgType3_Routed_To_ArgType0
s_cmp_eq_u32 s57, 0
s_cbranch_scc0 label_MultiGemm
label_ArgType3_Routed_To_ArgType0:
s_lshr_b32 s[sgprNumWorkGroups0], s[sgprSizesFree+0], 5 // s[sgprNumWorkGroups0] = s[sgprSizesFree+0] / 32
s_and_b32 s58, 31, s[sgprSizesFree+0]              // s58 = s[sgprSizesFree+0] % 32
s_cmp_gt_u32 s58, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups0], s[sgprNumWorkGroups0], 0 // Increment if remainder > 0
s_lshr_b32 s[sgprNumWorkGroups1], s[sgprSizesFree+1], 6 // s[sgprNumWorkGroups1] = s[sgprSizesFree+1] / 64
s_and_b32 s58, 63, s[sgprSizesFree+1]              // s58 = s[sgprSizesFree+1] % 64
s_cmp_gt_u32 s58, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups1], s[sgprNumWorkGroups1], 0 // Increment if remainder > 0
s_waitcnt lgkmcnt(0)                               // wait for 132/0 bytes of kern args over preload
s_branch label_MultiGemmEnd
label_MultiGemm:

/* Check if custom structure pointer is null */
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_IsExternalValid               // branch if ArgType == 2
s_mov_b32 s12, 200                                 // KernArgAddressOffset
s_mul_i32 s80, s56, 4
s_mov_b64 s[74:75], s[sgprKernArgAddress:sgprKernArgAddress+1]
s_branch label_IsExternalValidEnd
label_IsExternalValid:
s_mov_b32 s12, 284
s_mov_b32 s80, 0
s_mov_b64 s[74:75], s[sgprKernArgAddress:sgprKernArgAddress+1]
label_IsExternalValidEnd:
s_cmpk_eq_u32 s56, 1                               // if gemm_count is 1?
s_cbranch_scc1 label_GG_WaveSearch_OneGemm         // one gemm: the scalar path below

/* Grouped Gemm:: wave-parallel search, 64 gemms per chunk, 6 chunks per load */
s_waitcnt lgkmcnt(0)
v_and_b32 v32, 63, v[vgprSerial]                   // lane id
s_mov_b32 s11, 0                                   // first gemm of the load
s_mov_b32 s81, 0                                   // tiles before the chunk
label_GG_WaveSearch_Loop:
v_add_u32 v33, s11, v32                            // gemm index
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, 0, v33, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v33, v33, s12                         // gemm index * arg stride
v_add_u32 v33, s80, v33                            // + offset of the first gemm
global_load_dwordx4 v[8:11], v33, s[74:75]         // chunk 0: load M, N, B, K
s_add_u32 s78, s11, 64
s_cmp_ge_u32 s78, s56                              // chunk 1 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v33, s11, v32                            // gemm index
v_add_u32 v33, 64, v33
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, 0, v33, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v33, v33, s12                         // gemm index * arg stride
v_add_u32 v33, s80, v33                            // + offset of the first gemm
global_load_dwordx4 v[12:15], v33, s[74:75]        // chunk 1: load M, N, B, K
s_add_u32 s78, s11, 128
s_cmp_ge_u32 s78, s56                              // chunk 2 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v33, s11, v32                            // gemm index
v_add_u32 v33, 128, v33
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, 0, v33, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v33, v33, s12                         // gemm index * arg stride
v_add_u32 v33, s80, v33                            // + offset of the first gemm
global_load_dwordx4 v[16:19], v33, s[74:75]        // chunk 2: load M, N, B, K
s_add_u32 s78, s11, 192
s_cmp_ge_u32 s78, s56                              // chunk 3 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v33, s11, v32                            // gemm index
v_add_u32 v33, 192, v33
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, 0, v33, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v33, v33, s12                         // gemm index * arg stride
v_add_u32 v33, s80, v33                            // + offset of the first gemm
global_load_dwordx4 v[20:23], v33, s[74:75]        // chunk 3: load M, N, B, K
s_add_u32 s78, s11, 256
s_cmp_ge_u32 s78, s56                              // chunk 4 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v33, s11, v32                            // gemm index
v_add_u32 v33, 256, v33
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, 0, v33, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v33, v33, s12                         // gemm index * arg stride
v_add_u32 v33, s80, v33                            // + offset of the first gemm
global_load_dwordx4 v[24:27], v33, s[74:75]        // chunk 4: load M, N, B, K
s_add_u32 s78, s11, 320
s_cmp_ge_u32 s78, s56                              // chunk 5 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v33, s11, v32                            // gemm index
v_add_u32 v33, 320, v33
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, 0, v33, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v33, v33, s12                         // gemm index * arg stride
v_add_u32 v33, s80, v33                            // + offset of the first gemm
global_load_dwordx4 v[28:31], v33, s[74:75]        // chunk 5: load M, N, B, K
label_GG_WaveSearch_LoadsDone:
s_waitcnt vmcnt(0)
/* chunk 0 */
v_add_u32 v33, s11, v32                            // gemm index
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
v_lshrrev_b32 v34, 5, v8
v_and_b32 v36, 31, v8
v_cmp_lt_u32 vcc, 0, v36
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v34, vcc, v34, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v36, 6, v9
v_and_b32 v33, 63, v9
v_cmp_lt_u32 vcc, 0, v33
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v36, vcc, v36, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v34, v34, v36
v_mul_lo_u32 v34, v34, v10                         // * batch
v_cndmask_b32 v34, 0, v34, s[76:77]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v35, v34
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:1 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:2 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:4 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:8 bound_ctrl:0
v_add_u32 v35, v35, v36
s_nop 1
v_readlane_b32 s16, v35, 15                        // row 0 total
v_readlane_b32 s17, v35, 31                        // row 1 total
v_readlane_b32 s18, v35, 47                        // row 2 total
v_readlane_b32 s19, v35, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v33, s81                                 // tiles before this lane's row
v_mov_b32 v36, s16
v_cmp_lt_u32 s[76:77], 15, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s17
v_cmp_lt_u32 s[76:77], 31, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s18
v_cmp_lt_u32 s[76:77], 47, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_add_u32 v35, v35, v33                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v35      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit0
s_mov_b32 s81, s19
s_add_u32 s78, s11, 64
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last0
/* chunk 1 */
v_add_u32 v33, s11, v32                            // gemm index
v_add_u32 v33, 64, v33
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
v_lshrrev_b32 v34, 5, v12
v_and_b32 v36, 31, v12
v_cmp_lt_u32 vcc, 0, v36
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v34, vcc, v34, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v36, 6, v13
v_and_b32 v33, 63, v13
v_cmp_lt_u32 vcc, 0, v33
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v36, vcc, v36, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v34, v34, v36
v_mul_lo_u32 v34, v34, v14                         // * batch
v_cndmask_b32 v34, 0, v34, s[76:77]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v35, v34
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:1 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:2 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:4 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:8 bound_ctrl:0
v_add_u32 v35, v35, v36
s_nop 1
v_readlane_b32 s16, v35, 15                        // row 0 total
v_readlane_b32 s17, v35, 31                        // row 1 total
v_readlane_b32 s18, v35, 47                        // row 2 total
v_readlane_b32 s19, v35, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v33, s81                                 // tiles before this lane's row
v_mov_b32 v36, s16
v_cmp_lt_u32 s[76:77], 15, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s17
v_cmp_lt_u32 s[76:77], 31, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s18
v_cmp_lt_u32 s[76:77], 47, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_add_u32 v35, v35, v33                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v35      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit1
s_mov_b32 s81, s19
s_add_u32 s78, s11, 128
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last1
/* chunk 2 */
v_add_u32 v33, s11, v32                            // gemm index
v_add_u32 v33, 128, v33
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
v_lshrrev_b32 v34, 5, v16
v_and_b32 v36, 31, v16
v_cmp_lt_u32 vcc, 0, v36
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v34, vcc, v34, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v36, 6, v17
v_and_b32 v33, 63, v17
v_cmp_lt_u32 vcc, 0, v33
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v36, vcc, v36, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v34, v34, v36
v_mul_lo_u32 v34, v34, v18                         // * batch
v_cndmask_b32 v34, 0, v34, s[76:77]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v35, v34
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:1 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:2 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:4 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:8 bound_ctrl:0
v_add_u32 v35, v35, v36
s_nop 1
v_readlane_b32 s16, v35, 15                        // row 0 total
v_readlane_b32 s17, v35, 31                        // row 1 total
v_readlane_b32 s18, v35, 47                        // row 2 total
v_readlane_b32 s19, v35, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v33, s81                                 // tiles before this lane's row
v_mov_b32 v36, s16
v_cmp_lt_u32 s[76:77], 15, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s17
v_cmp_lt_u32 s[76:77], 31, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s18
v_cmp_lt_u32 s[76:77], 47, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_add_u32 v35, v35, v33                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v35      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit2
s_mov_b32 s81, s19
s_add_u32 s78, s11, 192
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last2
/* chunk 3 */
v_add_u32 v33, s11, v32                            // gemm index
v_add_u32 v33, 192, v33
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
v_lshrrev_b32 v34, 5, v20
v_and_b32 v36, 31, v20
v_cmp_lt_u32 vcc, 0, v36
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v34, vcc, v34, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v36, 6, v21
v_and_b32 v33, 63, v21
v_cmp_lt_u32 vcc, 0, v33
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v36, vcc, v36, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v34, v34, v36
v_mul_lo_u32 v34, v34, v22                         // * batch
v_cndmask_b32 v34, 0, v34, s[76:77]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v35, v34
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:1 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:2 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:4 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:8 bound_ctrl:0
v_add_u32 v35, v35, v36
s_nop 1
v_readlane_b32 s16, v35, 15                        // row 0 total
v_readlane_b32 s17, v35, 31                        // row 1 total
v_readlane_b32 s18, v35, 47                        // row 2 total
v_readlane_b32 s19, v35, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v33, s81                                 // tiles before this lane's row
v_mov_b32 v36, s16
v_cmp_lt_u32 s[76:77], 15, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s17
v_cmp_lt_u32 s[76:77], 31, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s18
v_cmp_lt_u32 s[76:77], 47, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_add_u32 v35, v35, v33                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v35      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit3
s_mov_b32 s81, s19
s_add_u32 s78, s11, 256
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last3
/* chunk 4 */
v_add_u32 v33, s11, v32                            // gemm index
v_add_u32 v33, 256, v33
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
v_lshrrev_b32 v34, 5, v24
v_and_b32 v36, 31, v24
v_cmp_lt_u32 vcc, 0, v36
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v34, vcc, v34, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v36, 6, v25
v_and_b32 v33, 63, v25
v_cmp_lt_u32 vcc, 0, v33
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v36, vcc, v36, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v34, v34, v36
v_mul_lo_u32 v34, v34, v26                         // * batch
v_cndmask_b32 v34, 0, v34, s[76:77]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v35, v34
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:1 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:2 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:4 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:8 bound_ctrl:0
v_add_u32 v35, v35, v36
s_nop 1
v_readlane_b32 s16, v35, 15                        // row 0 total
v_readlane_b32 s17, v35, 31                        // row 1 total
v_readlane_b32 s18, v35, 47                        // row 2 total
v_readlane_b32 s19, v35, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v33, s81                                 // tiles before this lane's row
v_mov_b32 v36, s16
v_cmp_lt_u32 s[76:77], 15, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s17
v_cmp_lt_u32 s[76:77], 31, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s18
v_cmp_lt_u32 s[76:77], 47, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_add_u32 v35, v35, v33                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v35      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit4
s_mov_b32 s81, s19
s_add_u32 s78, s11, 320
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last4
/* chunk 5 */
v_add_u32 v33, s11, v32                            // gemm index
v_add_u32 v33, 320, v33
v_cmp_gt_u32 s[76:77], s56, v33                    // index < gemm count
v_lshrrev_b32 v34, 5, v28
v_and_b32 v36, 31, v28
v_cmp_lt_u32 vcc, 0, v36
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v34, vcc, v34, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v36, 6, v29
v_and_b32 v33, 63, v29
v_cmp_lt_u32 vcc, 0, v33
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_addc_co_u32 v36, vcc, v36, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v34, v34, v36
v_mul_lo_u32 v34, v34, v30                         // * batch
v_cndmask_b32 v34, 0, v34, s[76:77]                // out-of-range lanes own no tiles
/* inclusive scan within each row of 16 lanes */
v_mov_b32 v35, v34
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:1 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:2 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:4 bound_ctrl:0
v_add_u32 v35, v35, v36
v_mov_b32 v36, 0
s_nop 1                                            // VALU write -> DPP read
v_mov_b32 v36, v35 row_shr:8 bound_ctrl:0
v_add_u32 v35, v35, v36
s_nop 1
v_readlane_b32 s16, v35, 15                        // row 0 total
v_readlane_b32 s17, v35, 31                        // row 1 total
v_readlane_b32 s18, v35, 47                        // row 2 total
v_readlane_b32 s19, v35, 63                        // row 3 total
s_nop 4
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v33, s81                                 // tiles before this lane's row
v_mov_b32 v36, s16
v_cmp_lt_u32 s[76:77], 15, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s17
v_cmp_lt_u32 s[76:77], 31, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_mov_b32 v36, s18
v_cmp_lt_u32 s[76:77], 47, v32
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v33, v33, v36, s[76:77]
v_add_u32 v35, v35, v33                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v35      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit5
s_mov_b32 s81, s19
s_add_u32 s78, s11, 384
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last5
s_add_u32 s11, s11, 384
s_branch label_GG_WaveSearch_Loop
label_GG_WaveSearch_Last0:
s_sub_u32 s79, s56, 1
s_sub_u32 s79, s79, s11                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select0
label_GG_WaveSearch_Hit0:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select0:
v_readlane_b32 s16, v8, s79
v_readlane_b32 s17, v9, s79
v_readlane_b32 s18, v10, s79
v_readlane_b32 s19, v11, s79
v_readlane_b32 s78, v34, s79                       // tiles of the gemm
v_readlane_b32 s81, v35, s79                       // inclusive tile prefix
s_add_u32 s11, s11, s79
s_add_u32 s11, s11, 1                              // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last1:
s_sub_u32 s79, s56, 65
s_sub_u32 s79, s79, s11                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select1
label_GG_WaveSearch_Hit1:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select1:
v_readlane_b32 s16, v12, s79
v_readlane_b32 s17, v13, s79
v_readlane_b32 s18, v14, s79
v_readlane_b32 s19, v15, s79
v_readlane_b32 s78, v34, s79                       // tiles of the gemm
v_readlane_b32 s81, v35, s79                       // inclusive tile prefix
s_add_u32 s11, s11, s79
s_add_u32 s11, s11, 65                             // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last2:
s_sub_u32 s79, s56, 129
s_sub_u32 s79, s79, s11                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select2
label_GG_WaveSearch_Hit2:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select2:
v_readlane_b32 s16, v16, s79
v_readlane_b32 s17, v17, s79
v_readlane_b32 s18, v18, s79
v_readlane_b32 s19, v19, s79
v_readlane_b32 s78, v34, s79                       // tiles of the gemm
v_readlane_b32 s81, v35, s79                       // inclusive tile prefix
s_add_u32 s11, s11, s79
s_add_u32 s11, s11, 129                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last3:
s_sub_u32 s79, s56, 193
s_sub_u32 s79, s79, s11                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select3
label_GG_WaveSearch_Hit3:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select3:
v_readlane_b32 s16, v20, s79
v_readlane_b32 s17, v21, s79
v_readlane_b32 s18, v22, s79
v_readlane_b32 s19, v23, s79
v_readlane_b32 s78, v34, s79                       // tiles of the gemm
v_readlane_b32 s81, v35, s79                       // inclusive tile prefix
s_add_u32 s11, s11, s79
s_add_u32 s11, s11, 193                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last4:
s_sub_u32 s79, s56, 257
s_sub_u32 s79, s79, s11                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select4
label_GG_WaveSearch_Hit4:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select4:
v_readlane_b32 s16, v24, s79
v_readlane_b32 s17, v25, s79
v_readlane_b32 s18, v26, s79
v_readlane_b32 s19, v27, s79
v_readlane_b32 s78, v34, s79                       // tiles of the gemm
v_readlane_b32 s81, v35, s79                       // inclusive tile prefix
s_add_u32 s11, s11, s79
s_add_u32 s11, s11, 257                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last5:
s_sub_u32 s79, s56, 321
s_sub_u32 s79, s79, s11                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select5
label_GG_WaveSearch_Hit5:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select5:
v_readlane_b32 s16, v28, s79
v_readlane_b32 s17, v29, s79
v_readlane_b32 s18, v30, s79
v_readlane_b32 s19, v31, s79
v_readlane_b32 s78, v34, s79                       // tiles of the gemm
v_readlane_b32 s81, v35, s79                       // inclusive tile prefix
s_add_u32 s11, s11, s79
s_add_u32 s11, s11, 321                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_OneGemm:

/* Grouped Gemm:: prefetch 1 arg load */
s_mov_b32 s11, 1
s_mov_b32 s81, 0
s_load_dwordx4 s[16:19], s[74:75], s80

/* Grouped Gemm:: noLoadLoop */
label_wgTable_noLoadLoop:
s_waitcnt lgkmcnt(0)
s_lshr_b32 s78, s16, 5                             // s78 = s16 / 32
s_and_b32 s76, 31, s16                             // s76 = s16 % 32
s_addc_u32 s78, s78, 0
s_lshr_b32 s79, s17, 6                             // s79 = s17 / 64
s_and_b32 s76, 63, s17                             // s76 = s17 % 64
s_addc_u32 s79, s79, 0
s_mul_i32 s78, s78, s79
s_mul_i32 s78, s78, s18
s_add_u32 s81, s81, s78

/* Grouped Gemm:: gemmIndex found */
label_FOUND:
s_sub_u32 s75, s11, 1
s_sub_u32 s74, s81, s78
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s74
/* Check if custom structure pointer is null */
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalStruct            // branch if ArgType == 2

/* Grouped Gemm: offset argument address to gemm */
/* Grouped Gemm: offset address from wg_table_start to args_start */
s_lshl2_add_u32 s[sgprKernArgAddress], s56, s[sgprKernArgAddress]
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0
/* Grouped Gemm: offset address from args_start to gemm_start */
s_mul_i32 s75, s75, 200                            // KernArgAddressOffset
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], s75
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0

/* Load Kernel Args */
s_load_dwordx16 s[20:35], s[sgprKernArgAddress:sgprKernArgAddress+1], 16 // 16
s_load_dwordx16 s[36:51], s[sgprKernArgAddress:sgprKernArgAddress+1], 80 // 80
s_load_dwordx4 s[52:55], s[sgprKernArgAddress:sgprKernArgAddress+1], 144 // 144
s_branch label_LoadExternalStructEnd
label_LoadExternalStruct:
/* Grouped Gemm: offset address from args_start to gemm_start */
s_mul_i32 s75, s75, 284
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], s75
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
s_load_dword s45, s[sgprKernArgAddress:sgprKernArgAddress+1], 168 // 168
label_LoadExternalStructEnd:
s_lshr_b32 s[sgprNumWorkGroups0], s[sgprSizesFree+0], 5 // s[sgprNumWorkGroups0] = s[sgprSizesFree+0] / 32
s_and_b32 s58, 31, s[sgprSizesFree+0]              // s58 = s[sgprSizesFree+0] % 32
s_cmp_gt_u32 s58, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups0], s[sgprNumWorkGroups0], 0 // Increment if remainder > 0
s_lshr_b32 s[sgprNumWorkGroups1], s[sgprSizesFree+1], 6 // s[sgprNumWorkGroups1] = s[sgprSizesFree+1] / 64
s_and_b32 s58, 63, s[sgprSizesFree+1]              // s58 = s[sgprSizesFree+1] % 64
s_cmp_gt_u32 s58, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups1], s[sgprNumWorkGroups1], 0 // Increment if remainder > 0
s_waitcnt lgkmcnt(0)                               // wait for 132/0 bytes of kern args over preload

/* Early stop if N(SizeFreeJ) == 0 */
s_cmp_eq_u32 s[sgprSizeJ], 0
s_cbranch_scc0 label_NoEarlyStop_N0
label_EarlyStop_if_N_is_0:
s_endpgm
label_NoEarlyStop_N0:

label_MultiGemmEnd:
v_mov_b32 v1, s[sgprItersPerTile]                  // Save ItersPerTile to VGPR v1
v_mov_b32 v2, s[sgprMagicNumberItersPerTile]       // Save MagicNumberItersPerTile to VGPR v2
v_mov_b32 v3, s[sgprMagicShiftItersPerTile]        // Save MagicShiftItersPerTile to VGPR v3
v_mov_b32 v4, s[sgprSKItersPerWG]                  // Save SKItersPerWG to VGPR v4
v_mov_b32 v5, s[sgprskGrid]                        // Save skGrid to VGPR v5
v_mov_b32 v6, s[sgprskTiles]                       // Save skTiles to VGPR v6
.set sgprItersPerTile, UNDEF
.set sgprMagicNumberItersPerTile, UNDEF
.set sgprMagicShiftItersPerTile, UNDEF
.set sgprSKItersPerWG, UNDEF
.set sgprskGrid, UNDEF
.set sgprskTiles, UNDEF
.set sgprSrdA, 40
.set sgprSrdB, 76
.set sgprSrdMXSA, 80
.set sgprSrdMXSB, 84

/* Short circuit condition if Alpha == 0, then sumDims=0 */
v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0                // s[Alpha] == 0.0f ?
s_cbranch_vccz label_AlphaNonZero                  // branch if s[Alpha] != 0
s_mov_b32 s[sgprSizesSum+0], 0                     // Set summation dim=0 if Alpha == 0
label_AlphaNonZero:
v_mov_b32 v7, s[sgprWorkGroup0]                    // Save mapped persistent rank to VGPR
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_SK_SplitInit                  // Jump to single kernel init
v_readfirstlane_b32 s15, v6
v_readfirstlane_b32 s38, v7
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_cvt_f32_u32 v8, s15                              // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_rcp_iflag_f32 v8, v8                             // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_mov_b32 v9, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v8, v9, v8                               // 2^32 / divisor
v_cvt_u32_f32 v8, v8                               // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_mul_lo_u32 v9, v8, s15                           // refine 2^32 / divisor
v_sub_u32 v9, 0, v9                                // refine 2^32 / divisor
v_mul_hi_u32 v9, v8, v9                            // refine 2^32 / divisor
v_add_u32 v8, v8, v9                               // refine 2^32 / divisor
v_mul_hi_u32 v8, s38, v8                           // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_mul_lo_u32 v9, v8, s15                           // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_sub_u32 v9, s38, v9                              // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_cmpx_ge_u32 exec, v9, s15                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s15                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v9, s15                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s15                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s13, v8                        // quotient
v_readfirstlane_b32 s14, v9                        // remainder
v_readfirstlane_b32 s39, v4
v_readfirstlane_b32 s40, v1
s_mul_i32 s38, s15, s39
s_sub_u32 s38, s40, s38                            // extraIters = itersPerTile - SkSplit * skItersPerWG
s_mul_i32 s[sgprPersistentIteration], s14, s39     // StreamK starting iteration (case: after extra iters)
s_cmp_lt_u32 s14, s38                              // Check if WG gets an extra iteration
s_cbranch_scc1 label_SK_HasExtra                   // Has extra iter
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s38 // This WG does not have an extra iteration
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s39 // StreamK ending iteration (case: after extra iters)
s_branch label_SK_DoneExtra                        // Done init for parallel reduction
label_SK_HasExtra:
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s14 // This WG has an extra iteration
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s39 // StreamK ending iteration (case: after extra iters)
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], 1 // StreamK ending iteration (case: after extra iters)
label_SK_DoneExtra:
s_mul_i32 s13, s13, s40                            // Tile offset = tilesIdx * itersPerTile
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s13 // Offset to correct tile
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s13 // Offset to correct tile
s_mov_b32 s[sgprSkPartialIdx], s14                 // Save partial idx for SrdD calculation
s_branch label_SK_InitDone                         // Done init for parallel reduction
label_SK_SplitInit:
v_readfirstlane_b32 s13, v7
v_readfirstlane_b32 s14, v1
s_mul_i32 s[sgprPersistentIteration], s13, s14     // DP starting iteration (case: DP work to do)
s_mul_i32 s13, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1] // totalTiles = nwg0 * nwg1
s_mul_i32 s13, s13, s[sgprSizesFree+2]             // totalTiles *= batch dim 0
v_readfirstlane_b32 s15, v1
s_mul_i32 s13, s13, s15                            // totalIters = totalTiles * itersPerTile
s_mov_b32 s[sgprPersistentIterationEnd], s13       // DP ending iteration (case: only DP work to do)
v_readfirstlane_b32 s15, v6
s_mul_i32 s13, s15, s14                            // Total SK iters
s_cmp_lt_u32 s13, s[sgprPersistentIterationEnd]    // Check if there are DP tiles to do
s_cbranch_scc1 label_SK_InitDone                   // Done init
v_readfirstlane_b32 s13, v6
v_readfirstlane_b32 s38, v1
s_mul_i32 s13, s13, s38
v_readfirstlane_b32 s14, v4
v_readfirstlane_b32 s38, v5
s_mul_i32 s14, s14, s38
s_sub_u32 s13, s13, s14                            // skTiles * ItersPerTile - SKItersPerWG * skGrid
v_readfirstlane_b32 s38, v3                        // USO: read MagicShiftItersPerTile from VGPR cache
s_bitcmp1_b32 s38, 29                              // USO on? (bit 29 of MagicShiftItersPerTile); off -> historical global first-E mapping
s_cbranch_scc0 label_SK_GlobalExtraIters           // USO off -> historical global mapping
v_readfirstlane_b32 s38, v6
v_readfirstlane_b32 s39, v5
s_cmp_eq_u32 s38, 0                                // skTiles == 0?
s_cbranch_scc1 label_SK_AssignNoTiles              // no SK tiles -> global mapping
v_cvt_f32_u32 v8, s38                              // F = skGrid / skTiles, rem = skGrid % skTiles
v_rcp_iflag_f32 v8, v8                             // F = skGrid / skTiles, rem = skGrid % skTiles
v_mov_b32 v9, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v8, v9, v8                               // 2^32 / divisor
v_cvt_u32_f32 v8, v8                               // F = skGrid / skTiles, rem = skGrid % skTiles
v_mul_lo_u32 v9, v8, s38                           // refine 2^32 / divisor
v_sub_u32 v9, 0, v9                                // refine 2^32 / divisor
v_mul_hi_u32 v9, v8, v9                            // refine 2^32 / divisor
v_add_u32 v8, v8, v9                               // refine 2^32 / divisor
v_mul_hi_u32 v8, s39, v8                           // F = skGrid / skTiles, rem = skGrid % skTiles
v_mul_lo_u32 v9, v8, s38                           // F = skGrid / skTiles, rem = skGrid % skTiles
v_sub_u32 v9, s39, v9                              // F = skGrid / skTiles, rem = skGrid % skTiles
v_cmpx_ge_u32 exec, v9, s38                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s38                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v9, s38                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s38                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s14, v8                        // quotient
v_readfirstlane_b32 s15, v9                        // remainder
s_cmp_eq_u32 s15, 0                                // skGrid % skTiles == 0?
s_cbranch_scc1 label_SK_PerTileExtraIters          // all-partial -> per-tile extras
s_branch label_SK_GlobalExtraIters                 // ragged -> global mapping
label_SK_AssignNoTiles:
label_SK_GlobalExtraIters:
v_readfirstlane_b32 s38, v7
v_readfirstlane_b32 s14, v4
s_mul_i32 s[sgprPersistentIteration], s38, s14     // StreamK starting iteration (case: after extra iters)
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s13 // Add extra iters
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s14 // StreamK ending iteration (case: after extra iters)
s_add_u32 s15, s14, 1                              // Spread out extra iterations
s_mul_i32 s14, s38, s15                            // StreamK starting iteration (case: before extra iters)
s_add_u32 s15, s14, s15                            // StreamK ending iteration (case: before extra iters)
s_cmp_lt_u32 s38, s13                              // Check if lane gets an extra iteration
s_cselect_b32 s[sgprPersistentIteration], s14, s[sgprPersistentIteration] // Set start iter
s_cselect_b32 s[sgprPersistentIterationEnd], s15, s[sgprPersistentIterationEnd] // Set end iter
s_branch label_SK_AssignItersDone                  // skip per-tile path
label_SK_PerTileExtraIters:
s_mov_b32 s13, s14                                 // F = skGrid / skTiles
v_readfirstlane_b32 s38, v4
s_mov_b32 s[sgprPersistentIterationEnd], s38       // park W
v_readfirstlane_b32 s38, v7
v_cvt_f32_u32 v8, s13                              // q = w/F, s = w%F
v_rcp_iflag_f32 v8, v8                             // q = w/F, s = w%F
v_mov_b32 v9, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v8, v9, v8                               // 2^32 / divisor
v_cvt_u32_f32 v8, v8                               // q = w/F, s = w%F
v_mul_lo_u32 v9, v8, s13                           // refine 2^32 / divisor
v_sub_u32 v9, 0, v9                                // refine 2^32 / divisor
v_mul_hi_u32 v9, v8, v9                            // refine 2^32 / divisor
v_add_u32 v8, v8, v9                               // refine 2^32 / divisor
v_mul_hi_u32 v8, s38, v8                           // q = w/F, s = w%F
v_mul_lo_u32 v9, v8, s13                           // q = w/F, s = w%F
v_sub_u32 v9, s38, v9                              // q = w/F, s = w%F
v_cmpx_ge_u32 exec, v9, s13                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s13                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v9, s13                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s13                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s14, v8                        // quotient
v_readfirstlane_b32 s15, v9                        // remainder
v_readfirstlane_b32 s38, v1
s_mul_i32 s[sgprPersistentIteration], s14, s38     // q * ItersPerTile
s_mul_i32 s14, s15, s[sgprPersistentIterationEnd]  // s * SKItersPerWG
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s14 // q*I + s*W
s_mul_i32 s14, s13, s[sgprPersistentIterationEnd]  // F * SKItersPerWG
s_sub_u32 s14, s38, s14                            // remI = ItersPerTile - F*SKItersPerWG
s_min_u32 s13, s15, s14                            // min(s, remI)
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s13 // start = q*I + s*W + min(s, remI)
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s[sgprPersistentIterationEnd] // start + SKItersPerWG
s_cmp_lt_u32 s15, s14                              // s < remI?
s_cselect_b32 s13, 1, 0                            // extra iter within tile
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s13 // end = start + W + (s < remI)
label_SK_AssignItersDone:
v_readfirstlane_b32 s14, v6
v_readfirstlane_b32 s15, v1
s_mul_i32 s13, s14, s15                            // Total SK iters
s_min_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s13 // Cap ending iter at total SK iters
label_SK_InitDone:
s_mul_i32 s13, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1] // totalTiles = nwg0 * nwg1
s_mul_i32 s13, s13, s[sgprSizesFree+2]             // totalTiles *= batch dim 0
v_readfirstlane_b32 s14, v1
s_mul_i32 s13, s13, s14                            // totalIters = totalTiles * itersPerTile
s_cmp_lt_u32 s[sgprPersistentIteration], s13       // Make sure there's work to do
s_cbranch_scc1 label_NoBranch_0                    // Only branch on scc0
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s40, label_KernelEnd, 4                  // target branch offset
s_add_u32 s38, s38, s40                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_setpc_b64 s[38:39]                               // branch to label_KernelEnd
label_NoBranch_0:
// MXSA group span = roundUp(ceil(K/32), 8) * 32
s_add_u32 s[sgprStridesMXSA], s[sgprSizesSum], 31  // K + 32 - 1
s_lshr_b32 s[sgprStridesMXSA], s[sgprStridesMXSA], 5 // ceil(K/32) = K blocks
s_add_u32 s[sgprStridesMXSA], s[sgprStridesMXSA], 7 // + 8 - 1
s_lshr_b32 s[sgprStridesMXSA], s[sgprStridesMXSA], 3 // roundUp(K blocks, 8) / 8
s_lshl_b32 s[sgprStridesMXSA], s[sgprStridesMXSA], 3 // * 8 blocks * 1 bytes
// MXSB group span = roundUp(ceil(K/32), 8) * 32
s_add_u32 s[sgprStridesMXSB], s[sgprSizesSum], 31  // K + 32 - 1
s_lshr_b32 s[sgprStridesMXSB], s[sgprStridesMXSB], 5 // ceil(K/32) = K blocks
s_add_u32 s[sgprStridesMXSB], s[sgprStridesMXSB], 7 // + 8 - 1
s_lshr_b32 s[sgprStridesMXSB], s[sgprStridesMXSB], 3 // roundUp(K blocks, 8) / 8
s_lshl_b32 s[sgprStridesMXSB], s[sgprStridesMXSB], 8 // * 8 blocks * 32 bytes

/******************************************/
/* Persistent Loop Start                  */
/******************************************/
label_PersistentLoopStart:
/* Number of subtiles for A: 0 */
/* Number of subtiles for B: 0 */

/******************************************/
/* Begin setupNewTile                     */
/******************************************/

/* global read addresses: work-group */
/* graWorkGroup mapping */
/* REMOVE WHEN IMPLEMNTED: Placeholder for subtile based LR offset reset code */
// 
// 
// 
// 
// 
// 
// 
// 
/* StreamK calculate tile idx and map to WG */
v_readfirstlane_b32 s13, v2
v_readfirstlane_b32 s14, v3
s_mul_hi_u32 s39, s[sgprPersistentIteration], s13  // s_magic mul, div alg 2
s_lshr_b32 s40, s14, 31                            // tmpS = extract abit
s_mul_i32 s38, s[sgprPersistentIteration], s40     // s_magic mul, div alg 2
s_add_u32 s38, s38, s39
s_and_b32 s40, s14, 2147483647                     // tmpS = remove abit to final shift
s_lshr_b32 s38, s38, s40                           // sMagicDiv Alg 2
v_readfirstlane_b32 s13, v1
s_mul_i32 s39, s38, s13                            // Tile start iteration
s_add_u32 s40, s39, s13                            // Tile end iteration
s_sub_u32 s[sgprStreamKLocalStart], s[sgprPersistentIteration], s39 // Local iteration start
s_min_u32 s[sgprStreamKLocalEnd], s[sgprPersistentIterationEnd], s40 // 1. (Local) iteration end (SK tile)
s_sub_u32 s[sgprStreamKLocalEnd], s[sgprStreamKLocalEnd], s39 // 2. Local iteration end (SK tile)
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_SK_SplitUpdate                // Jump to single kernel update
s_mov_b32 s39, s[sgprPersistentIterationEnd]       // Parallel reduction, work contained to single partial tile
s_branch label_SK_UpdateDone                       // Done update for parallel reduction
label_SK_SplitUpdate:
s_mul_i32 s41, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1] // totalTiles = nwg0 * nwg1
s_mul_i32 s41, s41, s[sgprSizesFree+2]             // totalTiles *= batch dim 0
v_readfirstlane_b32 s13, v6
s_sub_u32 s41, s41, s13                            // dpTiles = totalTiles - skTiles
v_readfirstlane_b32 s13, v1
v_readfirstlane_b32 s14, v5
s_mul_i32 s41, s41, s13                            // dpSectionSize = dpTiles * ItersPerTile
s_mul_i32 s39, s14, s13                            // DP iterations shift
s_add_u32 s39, s39, s[sgprPersistentIteration]     // Add DP shift
s_cmp_lt_u32 s39, s41                              // Check if still in DP section
s_cbranch_scc1 label_SK_UpdateDone                 // Done update
s_mov_b32 s39, s40                                 // SK iterations shift
s_cmp_le_u32 s41, s[sgprPersistentIteration]       // Check if continuing in SK section
s_cbranch_scc1 label_SK_UpdateDone                 // Done update
s_mov_b32 s14, s41                                 // park dpSectionSize
s_mov_b32 s15, s38                                 // park current tile idx
v_readfirstlane_b32 s13, v6
v_readfirstlane_b32 s40, v1
s_mul_i32 s13, s13, s40
v_readfirstlane_b32 s38, v4
v_readfirstlane_b32 s40, v5
s_mul_i32 s38, s38, s40
s_sub_u32 s13, s13, s38                            // skTiles * ItersPerTile - SKItersPerWG * skGrid
v_readfirstlane_b32 s40, v3                        // USO: read MagicShiftItersPerTile from VGPR cache
s_bitcmp1_b32 s40, 29                              // USO on? (bit 29 of MagicShiftItersPerTile); off -> historical global first-E mapping
s_cbranch_scc0 label_SK_GlobalExtraIters_1         // USO off -> historical global mapping
v_readfirstlane_b32 s40, v6
v_readfirstlane_b32 s41, v5
s_cmp_eq_u32 s40, 0                                // skTiles == 0?
s_cbranch_scc1 label_SK_AssignNoTiles_1            // no SK tiles -> global mapping
v_cvt_f32_u32 v8, s40                              // F = skGrid / skTiles, rem = skGrid % skTiles
v_rcp_iflag_f32 v8, v8                             // F = skGrid / skTiles, rem = skGrid % skTiles
v_mov_b32 v9, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v8, v9, v8                               // 2^32 / divisor
v_cvt_u32_f32 v8, v8                               // F = skGrid / skTiles, rem = skGrid % skTiles
v_mul_lo_u32 v9, v8, s40                           // refine 2^32 / divisor
v_sub_u32 v9, 0, v9                                // refine 2^32 / divisor
v_mul_hi_u32 v9, v8, v9                            // refine 2^32 / divisor
v_add_u32 v8, v8, v9                               // refine 2^32 / divisor
v_mul_hi_u32 v8, s41, v8                           // F = skGrid / skTiles, rem = skGrid % skTiles
v_mul_lo_u32 v9, v8, s40                           // F = skGrid / skTiles, rem = skGrid % skTiles
v_sub_u32 v9, s41, v9                              // F = skGrid / skTiles, rem = skGrid % skTiles
v_cmpx_ge_u32 exec, v9, s40                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s40                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v9, s40                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s40                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s38, v8                        // quotient
v_readfirstlane_b32 s39, v9                        // remainder
s_cmp_eq_u32 s39, 0                                // skGrid % skTiles == 0?
s_cbranch_scc1 label_SK_PerTileExtraIters_1        // all-partial -> per-tile extras
s_branch label_SK_GlobalExtraIters_1               // ragged -> global mapping
label_SK_AssignNoTiles_1:
label_SK_GlobalExtraIters_1:
v_readfirstlane_b32 s40, v7
v_readfirstlane_b32 s38, v4
s_mul_i32 s[sgprPersistentIteration], s40, s38     // StreamK starting iteration (case: after extra iters)
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s13 // Add extra iters
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s38 // StreamK ending iteration (case: after extra iters)
s_add_u32 s39, s38, 1                              // Spread out extra iterations
s_mul_i32 s38, s40, s39                            // StreamK starting iteration (case: before extra iters)
s_add_u32 s39, s38, s39                            // StreamK ending iteration (case: before extra iters)
s_cmp_lt_u32 s40, s13                              // Check if lane gets an extra iteration
s_cselect_b32 s[sgprPersistentIteration], s38, s[sgprPersistentIteration] // Set start iter
s_cselect_b32 s[sgprPersistentIterationEnd], s39, s[sgprPersistentIterationEnd] // Set end iter
s_branch label_SK_AssignItersDone_1                // skip per-tile path
label_SK_PerTileExtraIters_1:
s_mov_b32 s13, s38                                 // F = skGrid / skTiles
v_readfirstlane_b32 s40, v4
s_mov_b32 s[sgprPersistentIterationEnd], s40       // park W
v_readfirstlane_b32 s40, v7
v_cvt_f32_u32 v8, s13                              // q = w/F, s = w%F
v_rcp_iflag_f32 v8, v8                             // q = w/F, s = w%F
v_mov_b32 v9, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v8, v9, v8                               // 2^32 / divisor
v_cvt_u32_f32 v8, v8                               // q = w/F, s = w%F
v_mul_lo_u32 v9, v8, s13                           // refine 2^32 / divisor
v_sub_u32 v9, 0, v9                                // refine 2^32 / divisor
v_mul_hi_u32 v9, v8, v9                            // refine 2^32 / divisor
v_add_u32 v8, v8, v9                               // refine 2^32 / divisor
v_mul_hi_u32 v8, s40, v8                           // q = w/F, s = w%F
v_mul_lo_u32 v9, v8, s13                           // q = w/F, s = w%F
v_sub_u32 v9, s40, v9                              // q = w/F, s = w%F
v_cmpx_ge_u32 exec, v9, s13                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s13                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v9, s13                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s13                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s38, v8                        // quotient
v_readfirstlane_b32 s39, v9                        // remainder
v_readfirstlane_b32 s40, v1
s_mul_i32 s[sgprPersistentIteration], s38, s40     // q * ItersPerTile
s_mul_i32 s38, s39, s[sgprPersistentIterationEnd]  // s * SKItersPerWG
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s38 // q*I + s*W
s_mul_i32 s38, s13, s[sgprPersistentIterationEnd]  // F * SKItersPerWG
s_sub_u32 s38, s40, s38                            // remI = ItersPerTile - F*SKItersPerWG
s_min_u32 s13, s39, s38                            // min(s, remI)
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s13 // start = q*I + s*W + min(s, remI)
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s[sgprPersistentIterationEnd] // start + SKItersPerWG
s_cmp_lt_u32 s39, s38                              // s < remI?
s_cselect_b32 s13, 1, 0                            // extra iter within tile
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s13 // end = start + W + (s < remI)
label_SK_AssignItersDone_1:
s_mov_b32 s38, s15                                 // restore current tile idx
s_add_u32 s39, s[sgprPersistentIteration], s14     // Offset to start of SK section
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s14 // Offset to start of SK section
s_mul_i32 s13, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1] // totalTiles = nwg0 * nwg1
s_mul_i32 s13, s13, s[sgprSizesFree+2]             // totalTiles *= batch dim 0
v_readfirstlane_b32 s14, v1
s_mul_i32 s13, s13, s14                            // totalIters = totalTiles * itersPerTile
s_min_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s13 // Cap ending iter at total SK iters
s_cmp_lt_u32 s[sgprPersistentIteration], s13       // Make sure there's work to do
s_cbranch_scc1 label_NoBranch_2                    // Only branch on scc0
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_KernelEnd, 4                  // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_KernelEnd
label_NoBranch_2:
label_SK_UpdateDone:
s_mov_b32 s[sgprPersistentIteration], s39          // Store current iteration
/* Map persistent tile index to wg0/1/2 */
s_mul_i32 s39, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1] // Total tiles
v_cvt_f32_u32 v8, s39                              // TileID // nWG0*nWG1
v_rcp_iflag_f32 v8, v8                             // TileID // nWG0*nWG1
v_mov_b32 v9, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v8, v9, v8                               // 2^32 / divisor
v_cvt_u32_f32 v8, v8                               // TileID // nWG0*nWG1
v_mul_lo_u32 v9, v8, s39                           // refine 2^32 / divisor
v_sub_u32 v9, 0, v9                                // refine 2^32 / divisor
v_mul_hi_u32 v9, v8, v9                            // refine 2^32 / divisor
v_add_u32 v8, v8, v9                               // refine 2^32 / divisor
v_mul_hi_u32 v8, s38, v8                           // TileID // nWG0*nWG1
v_mul_lo_u32 v9, v8, s39                           // TileID // nWG0*nWG1
v_sub_u32 v9, s38, v9                              // TileID // nWG0*nWG1
v_cmpx_ge_u32 exec, v9, s39                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s39                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v9, s39                        // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s39                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s[sgprWorkGroup2], v8          // quotient
v_readfirstlane_b32 s40, v9                        // remainder
v_cvt_f32_u32 v8, s[sgprNumWorkGroups0]            // TileID // nWG0
v_rcp_iflag_f32 v8, v8                             // TileID // nWG0
v_mov_b32 v9, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v8, v9, v8                               // 2^32 / divisor
v_cvt_u32_f32 v8, v8                               // TileID // nWG0
v_mul_lo_u32 v9, v8, s[sgprNumWorkGroups0]         // refine 2^32 / divisor
v_sub_u32 v9, 0, v9                                // refine 2^32 / divisor
v_mul_hi_u32 v9, v8, v9                            // refine 2^32 / divisor
v_add_u32 v8, v8, v9                               // refine 2^32 / divisor
v_mul_hi_u32 v8, s40, v8                           // TileID // nWG0
v_mul_lo_u32 v9, v8, s[sgprNumWorkGroups0]         // TileID // nWG0
v_sub_u32 v9, s40, v9                              // TileID // nWG0
v_cmpx_ge_u32 exec, v9, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v9, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v8, 1, v8                                // quotient + 1
v_sub_u32 v9, v9, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s[sgprWorkGroup1], v8          // quotient
v_readfirstlane_b32 s[sgprWorkGroup0], v9          // remainder

v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0                // s[Alpha] == 0.0f ?
s_cbranch_vccz label_SKAlphaCheck                  // branch if s[Alpha] != 0
s_cmp_eq_u32 s[sgprStreamKLocalStart], 0           // does wg start tile?
s_cbranch_scc1 label_NoBranch_4                    // Only branch on scc0
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_PersistentLoopClose, 4        // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_PersistentLoopClose
label_NoBranch_4:
v_readfirstlane_b32 s13, v1
s_mov_b32 s[sgprStreamKLocalEnd], s13              // Skip iterations
label_SKAlphaCheck:
/* WGM Calculation */
s_mov_b32 s13, s[sgprWGM]                          // Restore WGM
s_sext_i32_i16 s13, s13                            // Restore WGM
s_cmp_gt_i32 s13, 1                                // WGM > 1 ?
s_cbranch_scc1 label_WGMPositive                   // branch if WGM > 1
s_cmp_ge_i32 s13, 0                                // WGM >= 0 ?
s_cbranch_scc1 label_WGM                           // branch if WGM >= 0
s_abs_i32 s13, s13                                 // abs(WGM)
v_cvt_f64_u32 v[8:9], s13                          // s38 = s[sgprWorkGroup0] / s13
v_rcp_f64 v[8:9], v[8:9]                           // s38 = s[sgprWorkGroup0] / s13
v_cvt_f64_u32 v[10:11], s[sgprWorkGroup0]          // s38 = s[sgprWorkGroup0] / s13
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s38 = s[sgprWorkGroup0] / s13
v_cvt_u32_f64 v8, v[8:9]                           // s38 = s[sgprWorkGroup0] / s13
v_mul_lo_u32 v9, v8, s13                           // s38 = s[sgprWorkGroup0] / s13
v_sub_u32 v10, s[sgprWorkGroup0], v9               // s38 = s[sgprWorkGroup0] / s13
v_cmpx_ge_u32 exec, v10, s13                       // s38 = s[sgprWorkGroup0] / s13
v_add_u32 v8, v8, 1                                // s38 = s[sgprWorkGroup0] / s13
s_mov_b64 exec, -1                                 // Reset exec
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s38, v8                        // quotient
s_mul_i32 s39, s38, s13                            // quotient * non-magic divisor
s_sub_u32 s39, s[sgprWorkGroup0], s39              // WorkGroup0=remainder
s_mul_i32 s39, s39, s[sgprNumWorkGroups1]          // (wg1 % WGM)*NumWorkGroups1
s_add_u32 s39, s39, s[sgprWorkGroup1]              // wgSerial = wg0 + (wg1 % WGM)*NumWorkGroups1
v_cvt_f64_u32 v[8:9], s13                          // s14 = s[sgprNumWorkGroups0] / s13
v_rcp_f64 v[8:9], v[8:9]                           // s14 = s[sgprNumWorkGroups0] / s13
v_cvt_f64_u32 v[10:11], s[sgprNumWorkGroups0]      // s14 = s[sgprNumWorkGroups0] / s13
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s14 = s[sgprNumWorkGroups0] / s13
v_cvt_u32_f64 v8, v[8:9]                           // s14 = s[sgprNumWorkGroups0] / s13
v_mul_lo_u32 v9, v8, s13                           // s14 = s[sgprNumWorkGroups0] / s13
v_sub_u32 v10, s[sgprNumWorkGroups0], v9           // s14 = s[sgprNumWorkGroups0] / s13
v_cmpx_ge_u32 exec, v10, s13                       // s14 = s[sgprNumWorkGroups0] / s13
v_add_u32 v8, v8, 1                                // s14 = s[sgprNumWorkGroups0] / s13
s_mov_b64 exec, -1                                 // Reset exec
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s14, v8                        // quotient
s_mul_i32 s15, s13, s14                            // quotient * non-magic divisor
s_sub_u32 s15, s[sgprNumWorkGroups0], s15          // NumWorkGroups0=remainder
s_cmp_eq_u32 s15, 0                                // remainder == 0 ?
s_cmov_b32 s15, s13                                // remainder = WGM if remainder == 0
s_cmp_ge_u32 s38, s14                              // blockId >= numFullBlocks ?
s_cselect_b32 s14, s15, s13
v_cvt_f64_u32 v[8:9], s14                          // s[sgprWorkGroup1] = s39 / s14
v_rcp_f64 v[8:9], v[8:9]                           // s[sgprWorkGroup1] = s39 / s14
v_cvt_f64_u32 v[10:11], s39                        // s[sgprWorkGroup1] = s39 / s14
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s[sgprWorkGroup1] = s39 / s14
v_cvt_u32_f64 v8, v[8:9]                           // s[sgprWorkGroup1] = s39 / s14
v_mul_lo_u32 v9, v8, s14                           // s[sgprWorkGroup1] = s39 / s14
v_sub_u32 v10, s39, v9                             // s[sgprWorkGroup1] = s39 / s14
v_cmpx_ge_u32 exec, v10, s14                       // s[sgprWorkGroup1] = s39 / s14
v_add_u32 v8, v8, 1                                // s[sgprWorkGroup1] = s39 / s14
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v9, v8, s14                           // s[sgprWorkGroup1] = s39 / s14
v_sub_u32 v10, s39, v9                             // s[sgprWorkGroup1] = s39 / s14
v_readfirstlane_b32 s[sgprWorkGroup1], v8          // quotient
v_readfirstlane_b32 s[sgprWorkGroup0], v10         // remainder
s_mul_i32 s[sgprWorkGroup0], s[sgprWorkGroup1], s14 // quotient * non-magic divisor
s_sub_u32 s[sgprWorkGroup0], s39, s[sgprWorkGroup0] // WorkGroup0=remainder
s_mul_i32 s38, s38, s13                            // blockId * WGM
s_add_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s38 // wg1 += blockId * WGM
s_branch label_WGM
label_WGMPositive:
s_mov_b32 s13, s13                                 // WGM
v_cvt_f64_u32 v[8:9], s13                          // s38 = s[sgprWorkGroup1] / s13
v_rcp_f64 v[8:9], v[8:9]                           // s38 = s[sgprWorkGroup1] / s13
v_cvt_f64_u32 v[10:11], s[sgprWorkGroup1]          // s38 = s[sgprWorkGroup1] / s13
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s38 = s[sgprWorkGroup1] / s13
v_cvt_u32_f64 v8, v[8:9]                           // s38 = s[sgprWorkGroup1] / s13
v_mul_lo_u32 v9, v8, s13                           // s38 = s[sgprWorkGroup1] / s13
v_sub_u32 v10, s[sgprWorkGroup1], v9               // s38 = s[sgprWorkGroup1] / s13
v_cmpx_ge_u32 exec, v10, s13                       // s38 = s[sgprWorkGroup1] / s13
v_add_u32 v8, v8, 1                                // s38 = s[sgprWorkGroup1] / s13
s_mov_b64 exec, -1                                 // Reset exec
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s38, v8                        // quotient
s_mul_i32 s39, s38, s13                            // quotient * non-magic divisor
s_sub_u32 s39, s[sgprWorkGroup1], s39              // WorkGroup1=remainder
s_mul_i32 s39, s39, s[sgprNumWorkGroups0]          // (wg1 % WGM)*NumWorkGroups0
s_add_u32 s39, s39, s[sgprWorkGroup0]              // wgSerial = wg0 + (wg1 % WGM)*NumWorkGroups0
v_cvt_f64_u32 v[8:9], s13                          // s14 = s[sgprNumWorkGroups1] / s13
v_rcp_f64 v[8:9], v[8:9]                           // s14 = s[sgprNumWorkGroups1] / s13
v_cvt_f64_u32 v[10:11], s[sgprNumWorkGroups1]      // s14 = s[sgprNumWorkGroups1] / s13
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s14 = s[sgprNumWorkGroups1] / s13
v_cvt_u32_f64 v8, v[8:9]                           // s14 = s[sgprNumWorkGroups1] / s13
v_mul_lo_u32 v9, v8, s13                           // s14 = s[sgprNumWorkGroups1] / s13
v_sub_u32 v10, s[sgprNumWorkGroups1], v9           // s14 = s[sgprNumWorkGroups1] / s13
v_cmpx_ge_u32 exec, v10, s13                       // s14 = s[sgprNumWorkGroups1] / s13
v_add_u32 v8, v8, 1                                // s14 = s[sgprNumWorkGroups1] / s13
s_mov_b64 exec, -1                                 // Reset exec
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s14, v8                        // quotient
s_mul_i32 s15, s13, s14                            // quotient * non-magic divisor
s_sub_u32 s15, s[sgprNumWorkGroups1], s15          // NumWorkGroups1=remainder
s_cmp_eq_u32 s15, 0                                // remainder == 0 ?
s_cmov_b32 s15, s13                                // remainder = WGM if remainder == 0
s_cmp_ge_u32 s38, s14                              // blockId >= numFullBlocks ?
s_cselect_b32 s14, s15, s13
v_cvt_f64_u32 v[8:9], s14                          // s[sgprWorkGroup0] = s39 / s14
v_rcp_f64 v[8:9], v[8:9]                           // s[sgprWorkGroup0] = s39 / s14
v_cvt_f64_u32 v[10:11], s39                        // s[sgprWorkGroup0] = s39 / s14
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s[sgprWorkGroup0] = s39 / s14
v_cvt_u32_f64 v8, v[8:9]                           // s[sgprWorkGroup0] = s39 / s14
v_mul_lo_u32 v9, v8, s14                           // s[sgprWorkGroup0] = s39 / s14
v_sub_u32 v10, s39, v9                             // s[sgprWorkGroup0] = s39 / s14
v_cmpx_ge_u32 exec, v10, s14                       // s[sgprWorkGroup0] = s39 / s14
v_add_u32 v8, v8, 1                                // s[sgprWorkGroup0] = s39 / s14
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v9, v8, s14                           // s[sgprWorkGroup0] = s39 / s14
v_sub_u32 v10, s39, v9                             // s[sgprWorkGroup0] = s39 / s14
v_readfirstlane_b32 s[sgprWorkGroup0], v8          // quotient
v_readfirstlane_b32 s[sgprWorkGroup1], v10         // remainder
s_mul_i32 s[sgprWorkGroup1], s[sgprWorkGroup0], s14 // quotient * non-magic divisor
s_sub_u32 s[sgprWorkGroup1], s39, s[sgprWorkGroup1] // WorkGroup1=remainder
s_mul_i32 s38, s38, s13                            // blockId * WGM
s_add_u32 s[sgprWorkGroup1], s[sgprWorkGroup1], s38 // wg1 += blockId * WGM
label_WGM:

/******************************************/
/* End setupNewTile                       */
/******************************************/
/* Compute shared offsets used by m0 in DTL loads */
v_lshrrev_b32 v8, 0x6, v[vgprSerial]               // Wave Id
s_mov_b32 s13, 16                                  // A: row offset
v_mov_b32 v11, 0                                   // A: one wave per partition
v_mov_b32 v12, v8                                  // A: partition = waveId
v_lshlrev_b32 v11, 0x3, v11                        // A: local row offset
v_mul_lo_u32 v12, s13, v12                         // A: wave row offset
v_add_u32 v9, v11, v12                             // A: row offset
s_mov_b32 s13, 64                                  // B: row offset
v_and_b32 v11, 0x1, v8                             // B: waveId % 2
v_lshrrev_b32 v12, 0x1, v8                         // B: waveId / 2
v_lshlrev_b32 v11, 0x3, v11                        // B: local row offset
v_mul_lo_u32 v12, s13, v12                         // B: wave row offset
v_add_u32 v10, v11, v12                            // B: row offset
v_lshlrev_b32 v9, 0x7, v9                          // Apply wave-specific offset for A
v_lshlrev_b32 v10, 0x7, v10                        // Apply wave-specific offset for B
s_nop 0                                            // Wait for VGPR to be ready
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrA], v9 // Store base LDS offset, will be modified
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrB], v10 // Store base LDS offset, will be modified
s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 0x2000
s_add_u32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], 28672
s_xor_b32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSwapB], s[sgprLocalWriteBaseAddrB], 28672
s_xor_b32 s[sgprSwapB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Compute shared offsets used by m0 in DTL loads */
v_lshrrev_b32 v8, 0x6, v[vgprSerial]               // Wave Id
v_lshlrev_b32 v8, 0xa, v8                          // Apply wave-specific common offset (1024) for A/B
s_nop 0                                            // Wait for VGPR to be ready
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrMXSA], v8 // Store base LDS offset, will be modified
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrMXSB], v8 // Store base LDS offset, will be modified
s_add_u32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], 0x6000
s_add_u32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], 0x6800
s_add_u32 s[sgprSwapMXSA], s[sgprLocalWriteBaseAddrMXSA], 28672
s_xor_b32 s[sgprSwapMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
s_add_u32 s[sgprSwapMXSB], s[sgprLocalWriteBaseAddrMXSB], 28672
s_xor_b32 s[sgprSwapMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]

/* global read addresses: addresses a */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s91, s[sgprWorkGroup0], 32            // WorkGroup[01] * roundup(MT/1)
s_mul_i32 s90, s[sgprWorkGroup0], 32               // WorkGroup[01] * roundup(MT/1)
s_sub_u32 s88, s[sgprSizeI], s90                   // numToEnd = size - WG*MT
s_min_u32 s88, s88, 32                             // min (numBlkToEnd, roundup(MT/1))
s_sub_u32 s88, s88, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s89, s88, s[sgprStrideA0I]            // numLine * stride
s_mul_i32 s88, s88, s[sgprStrideA0I]               // numLine * stride
s_add_u32 s88, s88, 256                            // + DepthU (one K step)
s_lshl_b32 s[sgprSrdA+2], s88, 0                   // buffer_load limit for A (tile-boundary, avoids 32-bit overflow) (multiple bpe)
s_mul_hi_u32 s91, s90, s[sgprStrideA0I]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s90, s90, s[sgprStrideA0I]               // tlu=0, scaled tile-offset by stride
s_mul_i32 s88, s[sgprStreamKLocalStart], 256       // StreamK tile start offset
s_mul_hi_u32 s89, s88, constStrideAL               // StreamK tile start offset
s_mul_i32 s88, s88, constStrideAL                  // StreamK tile start offset
s_add_u32 s90, s90, s88                            // accum GsuOffset term to tilestart
s_addc_u32 s91, s91, s89                           // accum GsuOffset term to tilestart
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadA
s_mul_i32 s88, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadA_End
s_add_u32 s88, s88, s[sgprAddressA+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s89, s[sgprAddressA+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdA:sgprSrdA+1], s[88:89], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[88:89], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xd8 // Load batchOffsetA from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdA+0], s[sgprSrdA+0], s88        // Add batch offset to A address (low)
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], s89       // Add batch offset to A address (high)
s_sub_u32 s[sgprSrdA+0], s[sgprSrdA+0], 0          // pre-pad to make room for possible pointer shift
s_subb_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // pre-pad to make room for possible pointer shift
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdA+0], s90, s[sgprSrdA+0]        // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdA+1], s91, s[sgprSrdA+1]       // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadA_End
label_StridedBatchedGemmLoadA:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s89, s[sgprStrideAK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s88, s[sgprStrideAK], s[sgprWorkGroup2]  // Stride*WG
s_add_u32 s90, s90, s88                            // accum wg term to tilestart
s_addc_u32 s91, s91, s89                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdA+0], s[sgprAddressA+0], s90    // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdA+1], s[sgprAddressA+1], s91   // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadA_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdA+3], Srd127_96                 // Set bits 127_96 in SRD

/* global read addresses: addresses mxsa */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s91, s[sgprWorkGroup0], 1             // WorkGroup[01] * roundup(MT/32)
s_mul_i32 s90, s[sgprWorkGroup0], 1                // WorkGroup[01] * roundup(MT/32)
s_add_u32 s88, s[sgprSizeI], 31                    // size + 32 - 1
s_lshr_b32 s88, s88, 5                             // roundup(size/32)
s_sub_u32 s88, s88, s90                            // numBlkToEnd = roundUp(size/32) - tileStart_blk
s_min_u32 s88, s88, 1                              // min (numBlkToEnd, roundup(MT/32))
s_sub_u32 s88, s88, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s89, s88, s[sgprStrideMXSA0I]         // numLine * stride
s_mul_i32 s88, s88, s[sgprStrideMXSA0I]            // numLine * stride
s_add_u32 s[sgprSrdMXSA+2], s88, s[sgprStrideMXSA0I] // compact full-panel buffer_load limit
s_mul_hi_u32 s91, s90, s[sgprStrideMXSA0I]         // tlu=0, scaled tile-offset by stride
s_mul_i32 s90, s90, s[sgprStrideMXSA0I]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s88, s[sgprStreamKLocalStart], 8         // StreamK tile start offset
s_mul_hi_u32 s89, s88, 1                           // StreamK tile start offset
s_mul_i32 s88, s88, 1                              // StreamK tile start offset
s_add_u32 s90, s90, s88                            // accum GsuOffset term to tilestart
s_addc_u32 s91, s91, s89                           // accum GsuOffset term to tilestart
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadMXSA
s_mul_i32 s88, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadMXSA_End
s_add_u32 s88, s88, s[sgprAddressMXSA+0]           // Offsetting to the location [Lower half of address]
s_addc_u32 s89, s[sgprAddressMXSA+1], 0            // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdMXSA:sgprSrdMXSA+1], s[88:89], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[88:89], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xe0 // Load batchOffsetMXSA from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdMXSA+0], s[sgprSrdMXSA+0], s88  // Add batch offset to MXSA address (low)
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], s89 // Add batch offset to MXSA address (high)
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSA+0], s90, s[sgprSrdMXSA+0]  // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSA+1], s91, s[sgprSrdMXSA+1] // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadMXSA_End
label_StridedBatchedGemmLoadMXSA:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s89, s[sgprStrideMXSAK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s88, s[sgprStrideMXSAK], s[sgprWorkGroup2] // Stride*WG
s_add_u32 s90, s90, s88                            // accum wg term to tilestart
s_addc_u32 s91, s91, s89                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSA+0], s[sgprAddressMXSA+0], s90 // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSA+1], s[sgprAddressMXSA+1], s91 // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadMXSA_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdMXSA+3], Srd127_96              // Set bits 127_96 in SRD

/* global read addresses: addresses b */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s91, s[sgprWorkGroup1], 64            // WorkGroup[01] * roundup(MT/1)
s_mul_i32 s90, s[sgprWorkGroup1], 64               // WorkGroup[01] * roundup(MT/1)
s_sub_u32 s88, s[sgprSizeJ], s90                   // numToEnd = size - WG*MT
s_min_u32 s88, s88, 64                             // min (numBlkToEnd, roundup(MT/1))
s_sub_u32 s88, s88, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s89, s88, s[sgprStrideB1J]            // numLine * stride
s_mul_i32 s88, s88, s[sgprStrideB1J]               // numLine * stride
s_add_u32 s88, s88, 256                            // + DepthU (one K step)
s_lshl_b32 s[sgprSrdB+2], s88, 0                   // buffer_load limit for B (tile-boundary, avoids 32-bit overflow) (multiple bpe)
s_mul_hi_u32 s91, s90, s[sgprStrideB1J]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s90, s90, s[sgprStrideB1J]               // tlu=0, scaled tile-offset by stride
s_mul_i32 s88, s[sgprStreamKLocalStart], 256       // StreamK tile start offset
s_mul_hi_u32 s89, s88, constStrideBL               // StreamK tile start offset
s_mul_i32 s88, s88, constStrideBL                  // StreamK tile start offset
s_add_u32 s90, s90, s88                            // accum GsuOffset term to tilestart
s_addc_u32 s91, s91, s89                           // accum GsuOffset term to tilestart
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadB
s_mul_i32 s88, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadB_End
s_add_u32 s88, s88, s[sgprAddressB+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s89, s[sgprAddressB+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdB:sgprSrdB+1], s[88:89], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[88:89], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xe0 // Load batchOffsetB from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdB+0], s[sgprSrdB+0], s88        // Add batch offset to B address (low)
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], s89       // Add batch offset to B address (high)
s_sub_u32 s[sgprSrdB+0], s[sgprSrdB+0], 0          // pre-pad to make room for possible pointer shift
s_subb_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // pre-pad to make room for possible pointer shift
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdB+0], s90, s[sgprSrdB+0]        // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdB+1], s91, s[sgprSrdB+1]       // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadB_End
label_StridedBatchedGemmLoadB:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s89, s[sgprStrideBK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s88, s[sgprStrideBK], s[sgprWorkGroup2]  // Stride*WG
s_add_u32 s90, s90, s88                            // accum wg term to tilestart
s_addc_u32 s91, s91, s89                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdB+0], s[sgprAddressB+0], s90    // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdB+1], s[sgprAddressB+1], s91   // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadB_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdB+3], Srd127_96                 // Set bits 127_96 in SRD

/* global read addresses: addresses mxsb */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s91, s[sgprWorkGroup1], 2             // WorkGroup[01] * roundup(MT/32)
s_mul_i32 s90, s[sgprWorkGroup1], 2                // WorkGroup[01] * roundup(MT/32)
s_add_u32 s88, s[sgprSizeJ], 31                    // size + 32 - 1
s_lshr_b32 s88, s88, 5                             // roundup(size/32)
s_sub_u32 s88, s88, s90                            // numBlkToEnd = roundUp(size/32) - tileStart_blk
s_min_u32 s88, s88, 2                              // min (numBlkToEnd, roundup(MT/32))
s_sub_u32 s88, s88, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s89, s88, s[sgprStrideMXSB1J]         // numLine * stride
s_mul_i32 s88, s88, s[sgprStrideMXSB1J]            // numLine * stride
s_add_u32 s[sgprSrdMXSB+2], s88, 256               // buffer_load limit for MXSB
s_mul_hi_u32 s91, s90, s[sgprStrideMXSB1J]         // tlu=0, scaled tile-offset by stride
s_mul_i32 s90, s90, s[sgprStrideMXSB1J]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s88, s[sgprStreamKLocalStart], 256       // StreamK tile start offset
s_mul_hi_u32 s89, s88, 1                           // StreamK tile start offset
s_mul_i32 s88, s88, 1                              // StreamK tile start offset
s_add_u32 s90, s90, s88                            // accum GsuOffset term to tilestart
s_addc_u32 s91, s91, s89                           // accum GsuOffset term to tilestart
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadMXSB
s_mul_i32 s88, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadMXSB_End
s_add_u32 s88, s88, s[sgprAddressMXSB+0]           // Offsetting to the location [Lower half of address]
s_addc_u32 s89, s[sgprAddressMXSB+1], 0            // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdMXSB:sgprSrdMXSB+1], s[88:89], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[88:89], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xe0 // Load batchOffsetMXSB from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdMXSB+0], s[sgprSrdMXSB+0], s88  // Add batch offset to MXSB address (low)
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], s89 // Add batch offset to MXSB address (high)
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSB+0], s90, s[sgprSrdMXSB+0]  // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSB+1], s91, s[sgprSrdMXSB+1] // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadMXSB_End
label_StridedBatchedGemmLoadMXSB:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s89, s[sgprStrideMXSBK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s88, s[sgprStrideMXSBK], s[sgprWorkGroup2] // Stride*WG
s_add_u32 s90, s90, s88                            // accum wg term to tilestart
s_addc_u32 s91, s91, s89                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSB+0], s[sgprAddressMXSB+0], s90 // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSB+1], s[sgprAddressMXSB+1], s91 // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadMXSB_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdMXSB+3], Srd127_96              // Set bits 127_96 in SRD
/* TileInfo(tc=A, geometry=ABTilePair, mmaTileShape=[16, 128], localMMATileGrid=[1, 2], localSubtileGrid=[1, 2]) */
/* TileInfo(tc=B, geometry=ABTilePair, mmaTileShape=[16, 128], localMMATileGrid=[4, 2], localSubtileGrid=[4, 2]) */
/* TileInfo(tc=MXSA, geometry=MXScaleTilePair, mmaTileShape=[16, 4], localMMATileGrid=[1, 2], localSubtileGrid=[1, 1]) */
/* TileInfo(tc=MXSB, geometry=MXScaleTilePair, mmaTileShape=[16, 4], localMMATileGrid=[4, 2], localSubtileGrid=[1, 1]) */
/* TileInfo(tc=D, geometry=CDTile_1x1, mmaTileShape=[16, 16], localMMATileGrid=[1, 4], localSubtileGrid=[1.0, 4.0]) */
// Allocating v[8, 9] for A GR
// Allocating v[10, 12] for A LR
// Allocating v[11, 13] for A LR Swap
// Allocating v[14] for B GR
// Allocating v[15, 17] for B LR
// Allocating v[16, 18] for B LR Swap
// Allocating v[19] for MXSA GR
// Allocating v[21] for MXSA LR
// Allocating v[22] for MXSA LR Swap
// Allocating v[23] for MXSB GR
// Allocating v[24] for MXSB LR
// Allocating v[25] for MXSB LR Swap
/* GR Offset Calculation for Subtile Based Tiling */
v_lshrrev_b32 v31, 0x6, v[vgprSerial]              // Wave Id
v_and_b32 v32, v[vgprSerial], 63
v_and_b32 v26, v[vgprSerial], 7                    // get col_id in wave for 16B load
v_lshrrev_b32 v28, 0x3, v32                        // row id within wave
/* Swizzling */
v_lshrrev_b32 v33, 0x3, v32                        // row id within wave
v_lshrrev_b32 v33, 0x1, v33                        // lds row id
v_and_b32 v34, v33, 0x1                            // swap_bit = ldsRowId & 1
v_lshlrev_b32 v34, 0x2, v34                        // swap_bit * 4
v_xor_b32 v26, v26, v34                            // FP8 step1: block-swap colIdA
v_mov_b32 v27, v26                                 // colIdB = colIdA
v_and_b32 v34, v31, 0x1                            // wave_half = waveId & 1
v_lshlrev_b32 v34, 0x1, v34                        // rotation = wave_half * 2
v_and_b32 v35, v27, 0x4                            // FP8 step2: block_bit = colId & 4
v_and_b32 v27, v27, 0x3                            // K_group = colId & 3
v_add_u32 v27, v27, v34                            // K_group + rotation
v_and_b32 v27, v27, 0x3                            // (K_group+rotation) % 4
v_add_u32 v27, v27, v35                            // K_group_rot + block_bit
s_mov_b32 s38, 16                                  // A: row offset
v_mov_b32 v33, 0                                   // A: one wave per partition
v_mov_b32 v34, v31                                 // A: partition = waveId
v_lshlrev_b32 v33, 0x3, v33                        // A: local row offset
v_mul_lo_u32 v34, s38, v34                         // A: wave row offset
v_add_u32 v29, v33, v34                            // A: row offset
s_mov_b32 s38, 64                                  // B: row offset
v_and_b32 v33, 0x1, v31                            // B: waveId % 2
v_lshrrev_b32 v34, 0x1, v31                        // B: waveId / 2
v_lshlrev_b32 v33, 0x3, v33                        // B: local row offset
v_mul_lo_u32 v34, s38, v34                         // B: wave row offset
v_add_u32 v30, v33, v34                            // B: row offset
v_add_u32 v29, v28, v29                            // A: row offset
v_lshlrev_b32 v34, 0x4, v26                        // scale col_id by load_width
v_mul_lo_u32 v33, s[sgprStrideA0I], v29            // A: rowId * stride
v_lshlrev_b32 v33, 0x3, v33                        // A: rowId*stride*bpe
v_lshrrev_b32 v33, 0x3, v33                        // to bytes
v_add_u32 v8, v34, v33                             // A: GR row_offset
v_add_u32 v29, 8, v29                              // A: advance row for GR offset 1
v_and_b32 v34, v26, 0x4                            // A: block_bit = colId & 4
v_and_b32 v33, v26, 0x3                            // A: K_group = colId & 3
v_add_u32 v33, v33, 0x2                            // A: K_group + 2
v_and_b32 v33, v33, 0x3                            // A: (K_group+2) % 4
v_add_u32 v33, v33, v34                            // A: K_group_rot + block_bit
v_lshlrev_b32 v35, 0x4, v33                        // scale col_id by load_width
v_mul_lo_u32 v34, s[sgprStrideA0I], v29            // A: rowId * stride
v_lshlrev_b32 v34, 0x3, v34                        // A: rowId*stride*bpe
v_lshrrev_b32 v34, 0x3, v34                        // to bytes
v_add_u32 v9, v35, v34                             // A: GR row_offset
v_add_u32 v30, v28, v30                            // B: row offset
v_lshlrev_b32 v34, 0x4, v27                        // scale col_id by load_width
v_mul_lo_u32 v33, s[sgprStrideB1J], v30            // B: rowId * stride
v_lshlrev_b32 v33, 0x3, v33                        // B: rowId*stride*bpe
v_lshrrev_b32 v33, 0x3, v33                        // to bytes
v_add_u32 v14, v34, v33                            // B: GR row_offset
s_mul_i32 s13, 0x10, s[sgprStrideB1J]              // B: 16 rows offset, stride 16, 1
s_mul_i32 s14, 0x20, s[sgprStrideB1J]              // B: 16 rows offset, stride 16, 2
s_mul_i32 s15, 0x30, s[sgprStrideB1J]              // B: 16 rows offset, stride 16, 3
/* LR Offset Calculation for Subtile Based Tiling */
v_and_b32 v26, v[vgprSerial], 15                   // lane16 = laneId % 16
v_and_b32 v27, v[vgprSerial], 63                   // laneId
v_lshrrev_b32 v27, 0x4, v27                        // lane16Group = laneId // 16
v_lshrrev_b32 v28, 0x3, v26                        // lane16 >> 3 (1 if M-row >= 8)
v_lshlrev_b32 v28, 0x1, v28                        // rotation = 2 * (lane16 >> 3)
v_add_u32 v30, v27, v28                            // lane16Group + rotation
v_and_b32 v30, v30, 0x3                            // finalColId = (lane16Group + rotation) % 4
v_lshrrev_b32 v28, 0x1, v26                        // lane16 >> 1
v_and_b32 v28, v28, 0x1                            // swap_bit
v_lshlrev_b32 v28, 0x2, v28                        // swap_val = swap_bit * 4
v_add_u32 v30, v30, v28                            // colOffset_0 = finalColId + swap_val
v_xor_b32 v31, v30, 0x4                            // colOffset_1 = colOffset_0 ^ 4
v_lshlrev_b32 v29, 0x7, v26                        // rowOffset = lane16 * 128
v_lshlrev_b32 v10, 0x4, v30                        // A: col0 * 16
v_add_u32 v10, v10, v29                            // A: offset[0]
v_lshlrev_b32 v12, 0x4, v31                        // A: col1 * 16
v_add_u32 v12, v12, v29                            // A: offset[1]
v_lshlrev_b32 v15, 0x4, v30                        // B: col0 * 16
v_add_u32 v15, v15, v29                            // B: offset[0]
v_lshlrev_b32 v17, 0x4, v31                        // B: col1 * 16
v_add_u32 v17, v17, v29                            // B: offset[1]
v_lshrrev_b32 v26, 0x6, v[vgprSerial]              // waveId
s_mov_b32 s38, 0x800                               // A: interleave stride
v_mul_lo_u32 v26, s38, v26
v_add_u32 v10, v10, v26                            // A: wave partition LR offset
v_add_u32 v12, v12, v26                            // A: wave partition LR offset
v_lshrrev_b32 v26, 0x6, v[vgprSerial]              // waveId
v_lshrrev_b32 v26, 0x1, v26                        // B: waveId / 2
s_mov_b32 s38, 0x2000                              // B: interleave stride
v_mul_lo_u32 v26, s38, v26
v_add_u32 v15, v15, v26                            // B: wave partition LR offset
v_add_u32 v17, v17, v26                            // B: wave partition LR offset
s_mov_b32 s38, 8192                                // ldsStartOffsetB
v_add_u32 v15, s38, v15                            // B matrix offset in LDS
v_add_u32 v17, s38, v17                            // B matrix offset in LDS
s_mov_b32 s38, 28672                               // Store Total Lds Size for one buffer
v_add_u32 v11, v10, s38
v_xor_b32 v11, v10, v11
v_add_u32 v13, v12, s38
v_xor_b32 v13, v12, v13
v_add_u32 v16, v15, s38
v_xor_b32 v16, v15, v16
v_add_u32 v18, v17, s38
v_xor_b32 v18, v17, v18
// Computing GR Offset for MXSA
v_and_b32 v19, 0x0, v[vgprSerial]                  // MXSA compact: group = serial % 1
s_mov_b32 s38, s[sgprScaleGroupSpanMXSA]           // compact group row bytes
v_mul_lo_u32 v19, s38, v19                         // MXSA compact: group * row bytes
// Computing GR Offset for MXSB
v_lshrrev_b32 v26, 0x4, v[vgprSerial]              // MXSB: groupId = serial / 16, threadId = serial % 16
v_and_b32 v23, 0xf, v[vgprSerial]                  // MXSB: groupId = serial / 16, threadId = serial % 16
s_lshl_b32 s38, s[sgprScaleGroupSpanMXSB], 0       // *= bpe (1)
v_mul_lo_u32 v26, s38, v26                         // Apply scaleMXSB stride to each group
v_lshlrev_b32 v23, 0x4, v23                        // Scale by load width for each thread in group
v_add_u32 v23, v23, v26                            // Final offset calc
/* LR Offset Calculation for Scale Tensors */
v_lshrrev_b32 v26, 0x6, v[vgprSerial]              // scale: waveId
v_and_b32 v27, 1, v26                              // scaleMXSA: waveId % 2
s_mov_b32 s38, 1                                   // scaleMXSA: MMA tiles per wave
v_mul_lo_u32 v27, s38, v27                         // scaleMXSA: wave's first tile in the macrotile
v_and_b32 v20, 1, v27                              // scaleMXSA: wave starts in the 2nd half of a swizzle group?
v_lshrrev_b32 v27, 0x1, v27                        // scaleMXSA: wave's first swizzle group
s_mov_b32 s38, 256                                 // scaleMXSA: LDS bytes per swizzle group
v_mul_lo_u32 v21, s38, v27                         // scaleMXSA: partition offset
v_lshrrev_b32 v27, 1, v26                          // scaleMXSB: waveId / numWavesM
s_mov_b32 s38, 512                                 // scaleMXSB: scale region
v_mul_lo_u32 v24, s38, v27                         // scaleMXSB: partition offset
v_and_b32 v26, v[vgprSerial], 63                   // scale: laneId
v_lshrrev_b32 v27, 0x4, v26                        // scaleA compact: k_lo = laneId / 16
v_add_u32 v21, v27, v21                            // scaleA compact: lrOffset += k_lo
v_lshlrev_b32 v26, 0x2, v26                        // scale: laneId * 4
v_add_u32 v24, v26, v24                            // scaleB: lrOffset = laneId * 4
s_mov_b32 s38, 0x6000                              // scale: LDS offset for A scale
v_add_u32 v21, v21, s38                            // scaleA: +=LDS offset
s_mov_b32 s38, 0x6800                              // scale: LDS offset for B scale
v_add_u32 v24, v24, s38                            // scaleB: +=LDS offset
s_mov_b32 s38, 28672                               // scale: total LDS size for swap
v_add_u32 v25, v24, s38                            // scaleMXSB: LR swap
v_xor_b32 v25, v24, v25                            // scaleMXSB: LR swap
v_mov_b32 v22, 0x3010301                           // scaleMXSA: selector delta for a start mid-group
v_mul_lo_u32 v20, v22, v20                         // scaleMXSA: p * delta
v_mov_b32 v22, 0x3020100                           // scaleMXSA: identity byte selector
v_add_u32 v20, v20, v22                            // scaleMXSA: v_perm selector
v_mov_b32 v22, 0x7000                              // scaleMXSA: total LDS size for swap
v_add_u32 v22, v21, v22                            // scaleMXSA: LR swap
v_xor_b32 v22, v21, v22                            // scaleMXSA: LR swap
s_sub_u32 s[sgprLoopCounterL], s[sgprStreamKLocalEnd], s[sgprStreamKLocalStart] // StreamK loop counter = localEnd - localStart
v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0                // s[Alpha] == 0.0f ?
s_cbranch_vccz label_SKAlphaCheck_1                // branch if s[Alpha] != 0
s_mov_b32 s[sgprLoopCounterL], 0                   // Skip iterations
label_SKAlphaCheck_1:
s_and_b32 s57, 255, s[sgprSizesSum+0]              // s57 = s[sgprSizesSum+0] % 256
s_cmp_eq_u32 s57, 0                                // numIterL == 0
s_cselect_b32 s56, 0, 1                            // check if size uses tail loop
v_readfirstlane_b32 s38, v1
s_cmp_eq_u32 s[sgprStreamKLocalEnd], s38           // Check if WG processes final iteration of tile
s_cselect_b32 s56, s56, 0                          // this WG runs tail loop
s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], s56 // Adjust loop counter for tail loop
s_max_i32 s[sgprLoopCounterL], s[sgprLoopCounterL], 0 // Avoid setting negative value to loopCounter
s_mov_b32 s[sgprOrigLoopCounter], s[sgprLoopCounterL] // copy loop counter
// Vgprs used for D mma tile 0: [28, 29, 30, 31]
// Vgprs used for D mma tile 1: [32, 33, 34, 35]
// Vgprs used for D mma tile 2: [36, 37, 38, 39]
// Vgprs used for D mma tile 3: [40, 41, 42, 43]
s_branch label_Mxfp8OrdinaryPreloop
label_Mxfp8ExactPreloop:
/* MXFP8_ACCEPTED_PRELOOP start */
/* partition=0 subIterK=0 */
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8064
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10112
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:128 lds // grBaseId = 5, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6144
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 3, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14208
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 7, i= 0
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v23, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
s_add_u32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], 28672 // whole-K native GR stage advance
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 28672 // whole-K native GR stage advance
/* Scale SRD update: MXSB += 256 */
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
s_add_u32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], 28672 // whole-K native GR stage advance
/* Init D vgprTiles to zero */
v_mov_b32 v28, 0                                   // initD zero-src v28
v_mov_b32 v29, 0                                   // initD zero-src v29
v_mov_b32 v30, 0                                   // initD zero-src v30
v_mov_b32 v31, 0                                   // initD zero-src v31
v_mov_b32 v32, 0                                   // initD zero-src v32
v_mov_b32 v33, 0                                   // initD zero-src v33
v_mov_b32 v34, 0                                   // initD zero-src v34
v_mov_b32 v35, 0                                   // initD zero-src v35
v_mov_b32 v36, 0                                   // initD zero-src v36
v_mov_b32 v37, 0                                   // initD zero-src v37
v_mov_b32 v38, 0                                   // initD zero-src v38
v_mov_b32 v39, 0                                   // initD zero-src v39
v_mov_b32 v40, 0                                   // initD zero-src v40
v_mov_b32 v41, 0                                   // initD zero-src v41
v_mov_b32 v42, 0                                   // initD zero-src v42
v_mov_b32 v43, 0                                   // initD zero-src v43
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6144
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 3, i= 0
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v23, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8064
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10112
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:128 lds // grBaseId = 5, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14208
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 7, i= 0
s_waitcnt vmcnt(9)                                 // native accepted request recount
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
ds_read_b32 v26, v20 offset:0                      // aligned compact K-half scale group
ds_read_b32 v27, v20 offset:4                      // aligned compact K-half scale group
ds_read_b32 v126, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
ds_read_b32 v127, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
/* MXFP8_ACCEPTED_PRELOOP end */
s_branch label_Mxfp8PreloopReady
label_Mxfp8OrdinaryPreloop:
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // K < DepthU? skip prefetch GR to initC
s_cbranch_scc1 label_SkipPreloopGR                 // K < DepthU: skip prefetch GR, still run initC
/* PRELOOP start */
/* partition=0 subIterK=0 */
s_cmp_eq_u32 s[sgprMxfp8EarlyA], 1
s_cbranch_scc1 label_Mxfp8EarlyAConsumed
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3968
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4992
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 1
label_Mxfp8EarlyAConsumed:
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8064
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10112
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:128 lds // grBaseId = 5, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6144
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 3, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14208
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 7, i= 0
s_cmp_eq_u32 s[sgprMxfp8EarlyA], 1
s_cbranch_scc1 label_Mxfp8EarlyAConsumed_1
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v19, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
label_Mxfp8EarlyAConsumed_1:
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v23, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
/* Emit code to swap A GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Scale SRD update: MXSA += 8 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 8        // MXSA: advance SRD by 8 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], 8    // shrink num_records in lock-step with base advance
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale SRD update: MXSB += 256 */
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
/* Emit code to swap MXSB GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
label_SkipPreloopGR:
/* Init D vgprTiles to zero */
v_mov_b32 v28, 0                                   // initD zero-src v28
v_mov_b32 v29, 0                                   // initD zero-src v29
v_mov_b32 v30, 0                                   // initD zero-src v30
v_mov_b32 v31, 0                                   // initD zero-src v31
v_mov_b32 v32, 0                                   // initD zero-src v32
v_mov_b32 v33, 0                                   // initD zero-src v33
v_mov_b32 v34, 0                                   // initD zero-src v34
v_mov_b32 v35, 0                                   // initD zero-src v35
v_mov_b32 v36, 0                                   // initD zero-src v36
v_mov_b32 v37, 0                                   // initD zero-src v37
v_mov_b32 v38, 0                                   // initD zero-src v38
v_mov_b32 v39, 0                                   // initD zero-src v39
v_mov_b32 v40, 0                                   // initD zero-src v40
v_mov_b32 v41, 0                                   // initD zero-src v41
v_mov_b32 v42, 0                                   // initD zero-src v42
v_mov_b32 v43, 0                                   // initD zero-src v43
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // K < DepthU? initC done, run tail only
s_cbranch_scc0 label_NoBranch_14                   // Only branch on scc1
// K < DepthU: jump to tail loop (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipToEnd, 4                  // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipToEnd
label_NoBranch_14:
s_cmp_eq_u32 s[sgprMxfp8EarlyA], 1
s_cbranch_scc1 label_Mxfp8EarlyAConsumed_2
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 1
label_Mxfp8EarlyAConsumed_2:
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6144
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 3, i= 0
s_cmp_eq_u32 s[sgprMxfp8EarlyA], 1
s_cbranch_scc1 label_Mxfp8EarlyAConsumed_3
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v19, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
label_Mxfp8EarlyAConsumed_3:
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v23, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_cmp_eq_u32 s[sgprMxfp8EarlyA], 1
s_cbranch_scc1 label_Mxfp8EarlyAConsumed_4
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3968
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4992
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 1
label_Mxfp8EarlyAConsumed_4:
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8064
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10112
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:128 lds // grBaseId = 5, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14208
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 7, i= 0
s_cmp_eq_u32 s[sgprMxfp8EarlyA], 1
s_cbranch_scc1 label_Mxfp8EntryEligibilityReady

/* PLSIN: precompute fused full-tile eligibility -> PostLoopFusedStore */

/* PLSIN guard-hoist: fold no-tail into PostLoopFusedStore (pre-loop shadow) */
s_and_b32 s38, s[sgprSizesSum+0], 255              // bad = SizesSum %% DepthU (0 => NLL terminal, no tail)

/* PLSIN guard-hoist: fold beta==0 into PostLoopFusedStore (pre-loop shadow) */
s_or_b32 s38, s[sgprBeta+0], s38                   // bad |= Beta[0] (beta != 0 -> not fused)
s_and_b32 s56, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s56, 2                                // native external epilogue pointers
s_cbranch_scc1 label_Mxfp8ExternalOptionalPointers
s_load_dwordx2 s[88:89], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xb0
s_load_dwordx2 s[90:91], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xb8
s_load_dwordx2 s[92:93], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xa0
s_load_dwordx2 s[94:95], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xa8
s_branch label_Mxfp8OptionalPointersLoaded
label_Mxfp8ExternalOptionalPointers:
s_load_dwordx2 s[88:89], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xd8
s_load_dwordx2 s[90:91], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xe0
s_load_dwordx2 s[92:93], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xb8
s_load_dwordx2 s[94:95], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xc0
label_Mxfp8OptionalPointersLoaded:
s_waitcnt lgkmcnt(0)                               // native optional-pointer eligibility group
s_or_b32 s38, s88, s38
s_or_b32 s38, s89, s38
s_or_b32 s38, s90, s38
s_or_b32 s38, s91, s38
s_or_b32 s38, s92, s38
s_or_b32 s38, s93, s38
s_or_b32 s38, s94, s38
s_or_b32 s38, s95, s38
s_or_b32 s38, s[sgprStreamKLocalStart], s38        // bad |= StreamKLocalStart (not start -> split contributor, not fused)
v_readfirstlane_b32 s56, v1                        // ItersPerTile const -> sgpr
s_cmp_lg_u32 s[sgprStreamKLocalEnd], s56           // wg did not finish this tile ?
s_cselect_b32 s38, 1, s38                          // bad |= (not finish) -> split contributor, not fused
s_cmp_eq_u32 s38, 0                                // every folded sub-guard passed ?
s_cselect_b32 s[sgprPostLoopFusedStore], 1, 0      // tentatively fuse-eligible

/* PLSIN guard-hoist: fold alpha==1 into PostLoopFusedStore */
s_cmp_eq_u32 s[sgprAlpha], 1.0                     // Alpha == 1.0 ?
s_cselect_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], 0 // alpha != 1 -> not fused

/* PLSIN guard-hoist: fold full-tile M (WorkGroup0 < SizeX / 32) into PostLoopFusedStore */
s_lshr_b32 s39, s[sgprSizeI], 5                    // s39 = s[sgprSizeI] / 32
s_cmp_lt_u32 s[sgprWorkGroup0], s39                // full-tile in M ?
s_cselect_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], 0 // partial M tile -> not fused

/* PLSIN guard-hoist: fold full-tile N (WorkGroup1 < SizeX / 64) into PostLoopFusedStore */
s_lshr_b32 s39, s[sgprSizeJ], 6                    // s39 = s[sgprSizeJ] / 64
s_cmp_lt_u32 s[sgprWorkGroup1], s39                // full-tile in N ?
s_cselect_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], 0 // partial N tile -> not fused
label_Mxfp8EntryEligibilityReady:
s_cmp_eq_u32 s[sgprMxfp8EarlyA], 1
s_cbranch_scc0 label_Mxfp8OrdinaryWait
s_waitcnt vmcnt(9)                                 // native early-A request recount
s_branch label_Mxfp8EarlyWaitDone
label_Mxfp8OrdinaryWait:
s_waitcnt vmcnt(14)                                // Wait GR (per-subIterK: A=4 B=8 SA=1 SB=1): A=0 B=0 SA=0 SB=0
label_Mxfp8EarlyWaitDone:
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
ds_read_b32 v26, v20 offset:0                      // aligned compact K-half scale group
ds_read_b32 v27, v20 offset:4                      // aligned compact K-half scale group
ds_read_b32 v126, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
ds_read_b32 v127, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
s_cmp_le_u32 s[sgprLoopCounterL], 1                // LoopCounter LE 1?
s_cbranch_scc0 label_NoBranch_10                   // Only branch on scc1
// skip to NLL (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipToNLL, 4                  // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipToNLL
label_NoBranch_10:
s_cmp_le_u32 s[sgprLoopCounterL], 2                // LoopCounter LE 2?
s_cbranch_scc0 label_NoBranch_12                   // Only branch on scc1
// skip to NGLL (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipToNGLL, 4                 // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipToNGLL
label_NoBranch_12:
/* PRELOOP end */
s_branch label_Mxfp8FixedFiveFallback
label_Mxfp8PreloopReady:
/* MXFP8_FIXED_MAIN_0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v26, v20, v26                        // compact scale lane-byte selector
v_lshrrev_b32 v27, v20, v27                        // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v26, v126 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v26, v126 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
s_add_u32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], 28672 // whole-K native GR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v26, v127 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 28672 // whole-K native GR stage advance
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6144
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 3, i= 0
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v26, v127 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v27, v126 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v27, v126 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v27, v127 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
s_add_u32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], 28672 // whole-K native GR stage advance
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v23, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8064
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10112
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:128 lds // grBaseId = 5, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14208
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 7, i= 0
s_waitcnt vmcnt(9)                                 // native accepted request recount
s_barrier                                          // Barrier
v_add_u32 v10, 28672, v10                          // whole-K native LR stage advance
v_add_u32 v12, 28672, v12                          // whole-K native LR stage advance
v_add_u32 v15, 28672, v15                          // whole-K native LR stage advance
v_add_u32 v17, 28672, v17                          // whole-K native LR stage advance
v_add_u32 v21, 8, v21                              // native scale panel LR advance
v_add_u32 v24, 28672, v24                          // whole-K native LR stage advance
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
ds_read_b32 v124, v20 offset:0                     // aligned compact K-half scale group
ds_read_b32 v125, v20 offset:4                     // aligned compact K-half scale group
ds_read_b32 v128, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
ds_read_b32 v129, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v27, v127 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* MXFP8_FIXED_MAIN_0 end */
s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], 1
/* MXFP8_FIXED_MAIN_1 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v124, v20, v124                      // compact scale lane-byte selector
v_lshrrev_b32 v125, v20, v125                      // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v124, v128 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v124, v128 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
s_add_u32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], 28672 // whole-K native GR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v124, v129 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 28672 // whole-K native GR stage advance
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6144
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 3, i= 0
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v124, v129 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v125, v128 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v125, v128 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v125, v129 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
s_add_u32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], 28672 // whole-K native GR stage advance
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v23, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3968
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4992
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8064
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10112
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:128 lds // grBaseId = 5, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14208
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 7, i= 0
s_waitcnt vmcnt(13)                                // native accepted request recount
s_barrier                                          // Barrier
v_add_u32 v10, 28672, v10                          // whole-K native LR stage advance
v_add_u32 v12, 28672, v12                          // whole-K native LR stage advance
v_add_u32 v15, 28672, v15                          // whole-K native LR stage advance
v_add_u32 v17, 28672, v17                          // whole-K native LR stage advance
v_add_u32 v21, 8, v21                              // native scale panel LR advance
v_add_u32 v24, 28672, v24                          // whole-K native LR stage advance
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
ds_read_b32 v26, v20 offset:0                      // aligned compact K-half scale group
ds_read_b32 v27, v20 offset:4                      // aligned compact K-half scale group
ds_read_b32 v126, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
ds_read_b32 v127, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v125, v129 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* MXFP8_FIXED_MAIN_1 end */
s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], 1
/* MXFP8_FIXED_MAIN_2 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v26, v20, v26                        // compact scale lane-byte selector
v_lshrrev_b32 v27, v20, v27                        // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v26, v126 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v26, v126 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
s_add_u32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], 28672 // whole-K native GR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v26, v127 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 28672 // whole-K native GR stage advance
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6144
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 3, i= 0
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v26, v127 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v27, v126 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v27, v126 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v27, v127 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
s_add_u32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], 28672 // whole-K native GR stage advance
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v23, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3968
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4992
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8064
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10112
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:128 lds // grBaseId = 5, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14208
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 7, i= 0
s_waitcnt vmcnt(13)                                // native accepted request recount
s_barrier                                          // Barrier
v_add_u32 v10, 28672, v10                          // whole-K native LR stage advance
v_add_u32 v12, 28672, v12                          // whole-K native LR stage advance
v_add_u32 v15, 28672, v15                          // whole-K native LR stage advance
v_add_u32 v17, 28672, v17                          // whole-K native LR stage advance
v_add_u32 v21, 8, v21                              // native scale panel LR advance
v_add_u32 v24, 28672, v24                          // whole-K native LR stage advance
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
ds_read_b32 v124, v20 offset:0                     // aligned compact K-half scale group
ds_read_b32 v125, v20 offset:4                     // aligned compact K-half scale group
ds_read_b32 v128, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
ds_read_b32 v129, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v27, v127 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* MXFP8_FIXED_MAIN_2 end */
s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], 1

/* PostLoopStoreInNll front guard: FUSED iff (no tail) && beta==0 && full-tile, else PLAIN */

/* Fused-store guard: FULL eligibility hoisted (no-tail && beta==0 && full-tile(M,N) && SK-owner && alpha==1 && SAV==null) -> PostLoopFusedStore, else -> label_MXFP8_FIXED_NGLL_PlainNGLL */
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 1          // fused guard: hoisted full eligibility == 1?
s_cbranch_scc1 label_NoBranch_16                   // Only branch on scc0
// not eligible -> not fused (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_MXFP8_FIXED_NGLL_PlainNGLL, 4 // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_MXFP8_FIXED_NGLL_PlainNGLL
label_NoBranch_16:
/* MXFP8_FIXED_NGLL_PostLoopInitInNGLL */
/* MXFP8_FIXED_NGLL_INIT start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v124, v20, v124                      // compact scale lane-byte selector
v_lshrrev_b32 v125, v20, v125                      // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v124, v128 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
/* computeStoreVgprs */
v_lshrrev_b32 v134, 6, v[vgprSerial]               // 134 = Serial / 64
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v124, v128 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
v_lshrrev_b32 v135, 1, v134                        // 135 = 134 / 2
v_lshlrev_b32 v131, 6, v135                        // wave coordination offset 1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
s_add_u32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], 28672 // whole-K native GR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v124, v129 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
v_and_b32 v135, 15, v[vgprSerial]                  // v135 = v[vgprSerial] % 16
v_add_lshl_u32 v131, v135, v131, 0                 // coordination 1 = vwB *(wave_id1 + tid1)
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 28672 // whole-K native GR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v124, v129 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
v_mul_lo_u32 v132, v131, s[sgprStrideC1J]          //  offset 1
v_mul_lo_u32 v133, v131, s[sgprStrideD1J]          //  offset 1
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v125, v128 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
v_and_b32 v135, 1, v134                            // v135 = v134 % 2
v_lshlrev_b32 v135, 4, v135                        // wave coordination offset 0
s_waitcnt vmcnt(0)                                 // native accepted request recount
s_barrier                                          // Barrier
v_add_u32 v10, 28672, v10                          // whole-K native LR stage advance
v_add_u32 v12, 28672, v12                          // whole-K native LR stage advance
v_add_u32 v15, 28672, v15                          // whole-K native LR stage advance
v_add_u32 v17, 28672, v17                          // whole-K native LR stage advance
v_add_u32 v21, 8, v21                              // native scale panel LR advance
v_add_u32 v24, 28672, v24                          // whole-K native LR stage advance
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v125, v128 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
v_and_b32 v130, 63, v[vgprSerial]                  // v130 = v[vgprSerial] % 64
v_lshrrev_b32 v130, 4, v130                        // 130 = 130 / 16
ds_read_b32 v26, v20 offset:0                      // aligned compact K-half scale group
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v27, v20 offset:4                      // aligned compact K-half scale group
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v125, v129 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
v_lshlrev_b32 v130, 2, v130                        // thread0 * continuous_output
v_add_lshl_u32 v130, v135, v130, 0                 // coordination 0 = vwA *(wave_id0 + tid0)
ds_read_b32 v126, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
s_add_u32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], 28672 // whole-K native GR stage advance
ds_read_b32 v127, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v125, v129 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
s_mul_i32 s38, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v130, s38, v130                          // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
/* MXFP8_FIXED_NGLL_INIT end */
s_mul_i32 s38, 64, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v131, s38, v131                          // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1
s_branch label_MXFP8_FIXED_NGLL_PostInitNGLL       // PostLoopStoreInNll: PostLoopInitInNGLL done, skip plainNGLL
label_MXFP8_FIXED_NGLL_PlainNGLL:
/* MXFP8_FIXED_NGLL start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v124, v20, v124                      // compact scale lane-byte selector
v_lshrrev_b32 v125, v20, v125                      // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v124, v128 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v124, v128 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
s_add_u32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], 28672 // whole-K native GR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v124, v129 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 28672 // whole-K native GR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v124, v129 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v125, v128 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // native accepted request recount
s_barrier                                          // Barrier
v_add_u32 v10, 28672, v10                          // whole-K native LR stage advance
v_add_u32 v12, 28672, v12                          // whole-K native LR stage advance
v_add_u32 v15, 28672, v15                          // whole-K native LR stage advance
v_add_u32 v17, 28672, v17                          // whole-K native LR stage advance
v_add_u32 v21, 8, v21                              // native scale panel LR advance
v_add_u32 v24, 28672, v24                          // whole-K native LR stage advance
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v125, v128 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
ds_read_b32 v26, v20 offset:0                      // aligned compact K-half scale group
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v27, v20 offset:4                      // aligned compact K-half scale group
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v125, v129 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
ds_read_b32 v126, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
s_add_u32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], 28672 // whole-K native GR stage advance
ds_read_b32 v127, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v125, v129 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* MXFP8_FIXED_NGLL end */
label_MXFP8_FIXED_NGLL_PostInitNGLL:

/* PostLoopStoreInNll front guard: FUSED iff (no tail) && beta==0 && full-tile, else PLAIN */

/* Fused-store guard: FULL eligibility hoisted (no-tail && beta==0 && full-tile(M,N) && SK-owner && alpha==1 && SAV==null) -> PostLoopFusedStore, else -> label_MXFP8_FIXED_NLL_PlainNLL */
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 1          // fused guard: hoisted full eligibility == 1?
s_cbranch_scc1 label_NoBranch_18                   // Only branch on scc0
// not eligible -> not fused (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_MXFP8_FIXED_NLL_PlainNLL, 4   // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_MXFP8_FIXED_NLL_PlainNLL
label_NoBranch_18:
/* MXFP8_FIXED_NLL_FUSED start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v26, v20, v26                        // compact scale lane-byte selector
v_lshrrev_b32 v27, v20, v27                        // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v26, v126 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
.set sgprSrdD, 64
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v26, v126 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_nop 1                                            // alpha >= numSgprPreload, wait for kern args before
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v26, v127 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v26, v127 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
s_cmp_eq_u32 s38, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_RegularSrdInitializationDFused1
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmSrdInitiationDFused1 // Parallel Reduction for General Batched GEMM, Srd initialized to workspace
label_RegularSrdInitializationDFused1:  /// Regular SRD initialization for non-General Batched GEMM for D
s_mov_b64 s[sgprSrdD+0:sgprSrdD+0+1], s[sgprAddressD+0:sgprAddressD+0+1] // init SRD base address
s_branch label_GeneralBatchedGemmSrdInitiationDFused1_End
label_GeneralBatchedGemmSrdInitiationDFused1:  /// Handling General Batched GEMM SRD initialization
s_mov_b64 s[sgprSrdD+0:sgprSrdD+0+1], 0            // init SRD to 0
label_GeneralBatchedGemmSrdInitiationDFused1_End:  /// End of handling General Batched GEMM SRD initialization
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v27, v126 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_mov_b32 s[sgprSrdD+2], BufferOOB
s_waitcnt vmcnt(0)                                 // native accepted request recount
s_barrier                                          // Barrier
v_add_u32 v10, 28672, v10                          // whole-K native LR stage advance
v_add_u32 v12, 28672, v12                          // whole-K native LR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v27, v126 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_mov_b32 s[sgprSrdD+3], Srd127_96                 // Set bits 127_96 in post-loop SRD
v_add_u32 v15, 28672, v15                          // whole-K native LR stage advance
v_add_u32 v17, 28672, v17                          // whole-K native LR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v27, v127 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]

v_add_u32 v21, 8, v21                              // native scale panel LR advance
v_add_u32 v24, 28672, v24                          // whole-K native LR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v27, v127 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]

/* MXFP8_FIXED_NLL_FUSED end */
s_mul_i32 s76, MT1, s[sgprWorkGroup1]              // <- wg1*MT1
s_mul_hi_u32 s75, s76, s[sgprStrideD1J]            // ScaleD s76 by Stride
s_mul_i32 s74, s76, s[sgprStrideD1J]               // ScaleD s76 by Stride
s_lshl_b64 s[74:75], s[74:75], 1                   // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // add hi to SRD

s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
/* PostLoopStoreInNll 4d-3a: beta0/NonEdge D store inside FUSED NLL */
.set vgprValuC, 136
.set sgprAddressScaleA, 40
.set sgprAddressScaleB, 42
.set sgprAddressScaleAlphaVec, 56
.set sgprAddressBias, 60
.set sgprBiasType, 62
.set sgprBiasStride, 63
/* Check if custom structure pointer is null */
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s38, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalEpilogueStruct    // branch if ArgType == 2
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 160 // 160
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 176 // 176
s_load_dwordx4 s[60:63], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_branch label_LoadExternalEpilogueStructEnd
label_LoadExternalEpilogueStruct:
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 216 // 216
s_load_dwordx4 s[60:63], s[sgprKernArgAddress:sgprKernArgAddress+1], 224 // 224
label_LoadExternalEpilogueStructEnd:
s_cmp_eq_u32 s38, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadDFused1
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmLoadDFused1
label_StridedBatchedGemmLoadDFused1:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s75, s[sgprWorkGroup2], s[sgprStrideDK] // ScaleD s[sgprWorkGroup2] by Stride
s_mul_i32 s74, s[sgprWorkGroup2], s[sgprStrideDK]  // ScaleD s[sgprWorkGroup2] by Stride
s_lshl_b64 s[74:75], s[74:75], 1                   // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // add hi to SRD
s_branch label_GeneralBatchedGemmLoadDFused1_End
label_GeneralBatchedGemmLoadDFused1:  /// Computing the Batch Matrix's base address for General Batched GEMM
s_mul_i32 s74, 8, s[sgprWorkGroup2]                // Compute stride in bytes into Pointer Array
s_add_u32 s74, s74, s[sgprAddressD+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s75, s[sgprAddressD+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[74:75], s[74:75], 0               // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for the Matrix Address Load from the Pointer Array
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // Offsetting within the Batch Matrix [Lower half of address]
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // Offsetting within the Batch Matrix [Higher half of address]
s_load_dwordx2 s[74:75], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xc8 // Load batchOffsetD from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // Add matrix address to SRD (low)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // Add matrix address to SRD (high)
label_GeneralBatchedGemmLoadDFused1_End:  /// End of label GeneralBatchedGemmLoadDFused1

s_waitcnt 0                                        // PostLoopStoreInNll: drain NLL DS/global traffic before fused store
/* PostLoopStoreInNll init-hoist: reuse coord0/1/coutRowPtrD from PostLoopInitInNGLL */

/* PLSIN numIter<PGR: refill hoisted store coords when NGLL was skipped */
s_lshr_b32 s38, s[sgprSizesSum+0], 0x8             // numIter = SizesSum / DepthU
s_cmp_ge_u32 s38, 2                                // numIter >= PGR? (NGLL ran -> hoisted coords valid)
s_cbranch_scc1 label_PLSIN_coordsValid             // coords already computed by NGLL init-hoist -> skip recompute
/* computeStoreVgprs */
v_lshrrev_b32 v134, 6, v[vgprSerial]               // 134 = Serial / 64
v_lshrrev_b32 v135, 1, v134                        // 135 = 134 / 2
v_lshlrev_b32 v131, 6, v135                        // wave coordination offset 1
v_and_b32 v135, 15, v[vgprSerial]                  // v135 = v[vgprSerial] % 16
v_add_lshl_u32 v131, v135, v131, 0                 // coordination 1 = vwB *(wave_id1 + tid1)
v_mul_lo_u32 v132, v131, s[sgprStrideC1J]          //  offset 1
v_mul_lo_u32 v133, v131, s[sgprStrideD1J]          //  offset 1
v_and_b32 v135, 1, v134                            // v135 = v134 % 2
v_lshlrev_b32 v135, 4, v135                        // wave coordination offset 0
v_and_b32 v130, 63, v[vgprSerial]                  // v130 = v[vgprSerial] % 64
v_lshrrev_b32 v130, 4, v130                        // 130 = 130 / 16
v_lshlrev_b32 v130, 2, v130                        // thread0 * continuous_output
v_add_lshl_u32 v130, v135, v130, 0                 // coordination 0 = vwA *(wave_id0 + tid0)
s_mul_i32 s38, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v130, s38, v130                          // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
s_mul_i32 s38, 64, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v131, s38, v131                          // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1
label_PLSIN_coordsValid:

/******************************************/
/* Global Write Elements                  */
/******************************************/
s_waitcnt lgkmcnt(0)                               // wait for 40 bytes of kern args.

/* hoisted 16bit dwordx4 store lane math (wave-invariant, once per store) */
v_and_b32 v147, 63, v[vgprSerial]                  // lane_id = Serial & (WS-1)
v_lshrrev_b32 v147, 4, v147                        // lane_group = lane_id >> 4
v_lshlrev_b32 v147, 3, v147                        // vgprLaneGroupDelta = lane_group * 8
v_lshrrev_b32 v146, 3, v147                        // lane_group = vgprLaneGroupDelta >> 3
v_and_b32 v146, 1, v146                            // lane_group & 1
v_mul_lo_u32 v146, v146, 24                        // (lane_group&1)*12 rows = permlane16 row-byte delta
label_GW_B0_GSU1:
label_GW_B0_FD0_GSU1:
label_GW_B0_FD0_VW4_GSU1_Then:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4); (2,0,0,0:vw4); (3,0,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_lshl_u32 v134, v133, v130, 1                 // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=130, coord0Vgpr=130 (multiple bpe)

/* apply mask, calc new C and issue writes */

/* permlane16 row-byte delta already hoisted out of the batch preamble */

/* 16bit dwordx4: lane_group*8 already hoisted out of the batch preamble */
v_mov_b32 v[vgprValuC+16], v28                     // copy MI out reg to vreg[0]
v_mov_b32 v[vgprValuC+17], v29                     // copy MI out reg to vreg[1]
v_mov_b32 v[vgprValuC+18], v30                     // copy MI out reg to vreg[2]
v_mov_b32 v[vgprValuC+19], v31                     // copy MI out reg to vreg[3]

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+16], v[vgprValuC+17] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+18], v[vgprValuC+19] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
v_mov_b32 v[vgprValuC+20], v32                     // copy MI out reg to vreg[4]
v_mov_b32 v[vgprValuC+21], v33                     // copy MI out reg to vreg[5]
v_mov_b32 v[vgprValuC+22], v34                     // copy MI out reg to vreg[6]
v_mov_b32 v[vgprValuC+23], v35                     // copy MI out reg to vreg[7]
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
v_mov_b32 v[vgprValuC+24], v36                     // copy MI out reg to vreg[8]
v_mov_b32 v[vgprValuC+25], v37                     // copy MI out reg to vreg[9]
v_mov_b32 v[vgprValuC+26], v38                     // copy MI out reg to vreg[10]
v_mov_b32 v[vgprValuC+27], v39                     // copy MI out reg to vreg[11]
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
v_mov_b32 v[vgprValuC+28], v40                     // copy MI out reg to vreg[12]
v_mov_b32 v[vgprValuC+29], v41                     // copy MI out reg to vreg[13]
v_mov_b32 v[vgprValuC+30], v42                     // copy MI out reg to vreg[14]
v_mov_b32 v[vgprValuC+31], v43                     // copy MI out reg to vreg[15]
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+28], v[vgprValuC+29] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+30], v[vgprValuC+31] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
label_subtile_skip_orphan_N0_end:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_skip_orphan_N1_end:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_skip_orphan_N2_end:  /// end of N group blockIdxN=2 (M cbranch target)
label_subtile_skip_orphan_N3_end:  /// end of N group blockIdxN=3 (M cbranch target)
label_subtile_all_stores_end:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End                              // jump to end
label_GW_End:
.set sgprSrdD, UNDEF
.set sgprBiasStride, UNDEF
.set sgprBiasType, UNDEF
.set sgprAddressBias, UNDEF
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprAddressScaleB, UNDEF
.set sgprAddressScaleA, UNDEF
// PostLoopStoreInNll: FUSED done, skip PLAIN NLL + exit paths -> label_SkipPostLoopStore (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipPostLoopStore, 4          // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipPostLoopStore
label_MXFP8_FIXED_NLL_PlainNLL:
/* MXFP8_FIXED_NLL start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v26, v20, v26                        // compact scale lane-byte selector
v_lshrrev_b32 v27, v20, v27                        // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v26, v126 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v26, v126 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v26, v127 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v26, v127 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v27, v126 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // native accepted request recount
s_barrier                                          // Barrier
v_add_u32 v10, 28672, v10                          // whole-K native LR stage advance
v_add_u32 v12, 28672, v12                          // whole-K native LR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v27, v126 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
v_add_u32 v15, 28672, v15                          // whole-K native LR stage advance
v_add_u32 v17, 28672, v17                          // whole-K native LR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v27, v127 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
v_add_u32 v21, 8, v21                              // native scale panel LR advance
v_add_u32 v24, 28672, v24                          // whole-K native LR stage advance
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v27, v127 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* MXFP8_FIXED_NLL end */
label_MXFP8_FIXED_NLL_PostFusedNLL:
s_branch label_SkipToEnd
label_Mxfp8FixedFiveFallback:
/* MAINLOOP */
.align 16
label_LoopBeginL:
/* MAINLOOP_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v26, v20, v26                        // compact scale lane-byte selector
v_lshrrev_b32 v27, v20, v27                        // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v26, v126 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(14)                                // Wait GR (per-subIterK): A=2 B=8 SA=1 SB=1
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v26, v126 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v26, v127 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6144
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 3, i= 0
/* Scale SRD update: MXSA += 8 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 8        // MXSA: advance SRD by 8 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], 8    // shrink num_records in lock-step with base advance
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v19, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v26, v127 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v27, v126 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(13)                                // Wait GR (per-subIterK): A=2 B=8 SA=1 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v21, v21, v22
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v24, v24, v25
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v27, v126 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
ds_read_b32 v124, v20 offset:0                     // aligned compact K-half scale group
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v125, v20 offset:4                     // aligned compact K-half scale group
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v27, v127 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
ds_read_b32 v128, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b32 v129, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v23, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_barrier                                          // Barrier
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3968
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4992
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8064
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10112
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:128 lds // grBaseId = 5, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14208
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 7, i= 0
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v27, v127 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* MAINLOOP_C0 end */
s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], 1 // dec counterL (copy 0)
s_cmp_eq_u32 s[sgprLoopCounterL], 2                // counterL == 2? (copy 0 exit)
s_cbranch_scc0 label_NoBranch_20                   // Only branch on scc1
// copy 0 exit → NGLL_C0 (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_ExitC0, 4                     // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_ExitC0
label_NoBranch_20:
/* MAINLOOP_C1 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v124, v20, v124                      // compact scale lane-byte selector
v_lshrrev_b32 v125, v20, v125                      // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v124, v128 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(14)                                // Wait GR (per-subIterK): A=2 B=8 SA=1 SB=1
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v124, v128 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v124, v129 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6144
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 3, i= 0
/* Scale SRD update: MXSA += 8 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 8        // MXSA: advance SRD by 8 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], 8    // shrink num_records in lock-step with base advance
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v19, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v124, v129 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v125, v128 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(13)                                // Wait GR (per-subIterK): A=2 B=8 SA=1 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v21, v21, v22
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v24, v24, v25
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v125, v128 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
ds_read_b32 v26, v20 offset:0                      // aligned compact K-half scale group
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v27, v20 offset:4                      // aligned compact K-half scale group
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v125, v129 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
ds_read_b32 v126, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b32 v127, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v23, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_barrier                                          // Barrier
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3968
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4992
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8064
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10112
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:128 lds // grBaseId = 5, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14208
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 7, i= 0
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v125, v129 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* MAINLOOP_C1 end */
s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], 1 // dec counterL (copy 1)
s_cmp_eq_u32 s[sgprLoopCounterL], 2                // counterL == 2? (copy 1 exit)
s_cbranch_scc0 label_LoopBeginL                    // restart mainloop
label_SkipMainloop:
label_SkipToNGLL:
/* NGLL_C1 */

/* PostLoopStoreInNll front guard: FUSED iff (no tail) && beta==0 && full-tile, else PLAIN */

/* Fused-store guard: FULL eligibility hoisted (no-tail && beta==0 && full-tile(M,N) && SK-owner && alpha==1 && SAV==null) -> PostLoopFusedStore, else -> label_NGLL_C1_PlainNGLL */
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 1          // fused guard: hoisted full eligibility == 1?
s_cbranch_scc1 label_NoBranch_22                   // Only branch on scc0
// not eligible -> not fused (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_NGLL_C1_PlainNGLL, 4          // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_NGLL_C1_PlainNGLL
label_NoBranch_22:
/* NGLL_C1_PostLoopInitInNGLL */
/* NGLL_C1_INIT start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v26, v20, v26                        // compact scale lane-byte selector
v_lshrrev_b32 v27, v20, v27                        // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v26, v126 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
/* computeStoreVgprs */
v_lshrrev_b32 v134, 6, v[vgprSerial]               // 134 = Serial / 64
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v26, v126 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
v_lshrrev_b32 v135, 1, v134                        // 135 = 134 / 2
v_lshlrev_b32 v131, 6, v135                        // wave coordination offset 1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v26, v127 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
v_and_b32 v135, 15, v[vgprSerial]                  // v135 = v[vgprSerial] % 16
v_add_lshl_u32 v131, v135, v131, 0                 // coordination 1 = vwB *(wave_id1 + tid1)
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Scale SRD update: MXSA += 8 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 8        // MXSA: advance SRD by 8 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], 8    // shrink num_records in lock-step with base advance
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v26, v127 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
v_mul_lo_u32 v132, v131, s[sgprStrideC1J]          //  offset 1
v_mul_lo_u32 v133, v131, s[sgprStrideD1J]          //  offset 1
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v27, v126 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
v_and_b32 v135, 1, v134                            // v135 = v134 % 2
v_lshlrev_b32 v135, 4, v135                        // wave coordination offset 0
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v21, v21, v22
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v24, v24, v25
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v27, v126 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
v_and_b32 v130, 63, v[vgprSerial]                  // v130 = v[vgprSerial] % 64
v_lshrrev_b32 v130, 4, v130                        // 130 = 130 / 16
ds_read_b32 v124, v20 offset:0                     // aligned compact K-half scale group
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v125, v20 offset:4                     // aligned compact K-half scale group
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v27, v127 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
v_lshlrev_b32 v130, 2, v130                        // thread0 * continuous_output
v_add_lshl_u32 v130, v135, v130, 0                 // coordination 0 = vwA *(wave_id0 + tid0)
ds_read_b32 v128, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b32 v129, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v27, v127 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
s_mul_i32 s38, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v130, s38, v130                          // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
/* NGLL_C1_INIT end */
s_mul_i32 s38, 64, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v131, s38, v131                          // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1
s_branch label_NGLL_C1_PostInitNGLL                // PostLoopStoreInNll: PostLoopInitInNGLL done, skip plainNGLL
label_NGLL_C1_PlainNGLL:
/* NGLL_C1 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v26, v20, v26                        // compact scale lane-byte selector
v_lshrrev_b32 v27, v20, v27                        // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v26, v126 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v26, v126 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v26, v127 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Scale SRD update: MXSA += 8 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 8        // MXSA: advance SRD by 8 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], 8    // shrink num_records in lock-step with base advance
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v26, v127 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v27, v126 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v21, v21, v22
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v24, v24, v25
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v27, v126 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
ds_read_b32 v124, v20 offset:0                     // aligned compact K-half scale group
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v125, v20 offset:4                     // aligned compact K-half scale group
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v27, v127 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
ds_read_b32 v128, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b32 v129, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v27, v127 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* NGLL_C1 end */
label_NGLL_C1_PostInitNGLL:
/* NLL_C1 */

/* PostLoopStoreInNll front guard: FUSED iff (no tail) && beta==0 && full-tile, else PLAIN */

/* Fused-store guard: FULL eligibility hoisted (no-tail && beta==0 && full-tile(M,N) && SK-owner && alpha==1 && SAV==null) -> PostLoopFusedStore, else -> label_NLL_C1_PlainNLL */
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 1          // fused guard: hoisted full eligibility == 1?
s_cbranch_scc1 label_NoBranch_24                   // Only branch on scc0
// not eligible -> not fused (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_NLL_C1_PlainNLL, 4            // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_NLL_C1_PlainNLL
label_NoBranch_24:
/* NLL_C1_FUSED start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v124, v20, v124                      // compact scale lane-byte selector
v_lshrrev_b32 v125, v20, v125                      // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v124, v128 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
.set sgprSrdD, 64
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v124, v128 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_nop 1                                            // alpha >= numSgprPreload, wait for kern args before
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v124, v129 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v124, v129 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
s_cmp_eq_u32 s38, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_RegularSrdInitializationDFused2
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmSrdInitiationDFused2 // Parallel Reduction for General Batched GEMM, Srd initialized to workspace
label_RegularSrdInitializationDFused2:  /// Regular SRD initialization for non-General Batched GEMM for D
s_mov_b64 s[sgprSrdD+0:sgprSrdD+0+1], s[sgprAddressD+0:sgprAddressD+0+1] // init SRD base address
s_branch label_GeneralBatchedGemmSrdInitiationDFused2_End
label_GeneralBatchedGemmSrdInitiationDFused2:  /// Handling General Batched GEMM SRD initialization
s_mov_b64 s[sgprSrdD+0:sgprSrdD+0+1], 0            // init SRD to 0
label_GeneralBatchedGemmSrdInitiationDFused2_End:  /// End of handling General Batched GEMM SRD initialization
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v125, v128 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_mov_b32 s[sgprSrdD+2], BufferOOB
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v125, v128 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_mov_b32 s[sgprSrdD+3], Srd127_96                 // Set bits 127_96 in post-loop SRD
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v21, v21, v22
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v125, v129 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]

/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v24, v24, v25
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v125, v129 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]

/* NLL_C1_FUSED end */
s_mul_i32 s76, MT1, s[sgprWorkGroup1]              // <- wg1*MT1
s_mul_hi_u32 s75, s76, s[sgprStrideD1J]            // ScaleD s76 by Stride
s_mul_i32 s74, s76, s[sgprStrideD1J]               // ScaleD s76 by Stride
s_lshl_b64 s[74:75], s[74:75], 1                   // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // add hi to SRD

s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
/* PostLoopStoreInNll 4d-3a: beta0/NonEdge D store inside FUSED NLL */
.set vgprValuC, 136
.set sgprAddressScaleA, 40
.set sgprAddressScaleB, 42
.set sgprAddressScaleAlphaVec, 56
.set sgprAddressBias, 60
.set sgprBiasType, 62
.set sgprBiasStride, 63
/* Check if custom structure pointer is null */
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s38, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalEpilogueStruct_1  // branch if ArgType == 2
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 160 // 160
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 176 // 176
s_load_dwordx4 s[60:63], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_branch label_LoadExternalEpilogueStructEnd_1
label_LoadExternalEpilogueStruct_1:
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 216 // 216
s_load_dwordx4 s[60:63], s[sgprKernArgAddress:sgprKernArgAddress+1], 224 // 224
label_LoadExternalEpilogueStructEnd_1:
s_cmp_eq_u32 s38, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadDFused2
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmLoadDFused2
label_StridedBatchedGemmLoadDFused2:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s75, s[sgprWorkGroup2], s[sgprStrideDK] // ScaleD s[sgprWorkGroup2] by Stride
s_mul_i32 s74, s[sgprWorkGroup2], s[sgprStrideDK]  // ScaleD s[sgprWorkGroup2] by Stride
s_lshl_b64 s[74:75], s[74:75], 1                   // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // add hi to SRD
s_branch label_GeneralBatchedGemmLoadDFused2_End
label_GeneralBatchedGemmLoadDFused2:  /// Computing the Batch Matrix's base address for General Batched GEMM
s_mul_i32 s74, 8, s[sgprWorkGroup2]                // Compute stride in bytes into Pointer Array
s_add_u32 s74, s74, s[sgprAddressD+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s75, s[sgprAddressD+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[74:75], s[74:75], 0               // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for the Matrix Address Load from the Pointer Array
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // Offsetting within the Batch Matrix [Lower half of address]
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // Offsetting within the Batch Matrix [Higher half of address]
s_load_dwordx2 s[74:75], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xc8 // Load batchOffsetD from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // Add matrix address to SRD (low)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // Add matrix address to SRD (high)
label_GeneralBatchedGemmLoadDFused2_End:  /// End of label GeneralBatchedGemmLoadDFused2

s_waitcnt 0                                        // PostLoopStoreInNll: drain NLL DS/global traffic before fused store
/* PostLoopStoreInNll init-hoist: reuse coord0/1/coutRowPtrD from PostLoopInitInNGLL */

/* PLSIN numIter<PGR: refill hoisted store coords when NGLL was skipped */
s_lshr_b32 s38, s[sgprSizesSum+0], 0x8             // numIter = SizesSum / DepthU
s_cmp_ge_u32 s38, 2                                // numIter >= PGR? (NGLL ran -> hoisted coords valid)
s_cbranch_scc1 label_PLSIN_coordsValid_1           // coords already computed by NGLL init-hoist -> skip recompute
/* computeStoreVgprs */
v_lshrrev_b32 v134, 6, v[vgprSerial]               // 134 = Serial / 64
v_lshrrev_b32 v135, 1, v134                        // 135 = 134 / 2
v_lshlrev_b32 v131, 6, v135                        // wave coordination offset 1
v_and_b32 v135, 15, v[vgprSerial]                  // v135 = v[vgprSerial] % 16
v_add_lshl_u32 v131, v135, v131, 0                 // coordination 1 = vwB *(wave_id1 + tid1)
v_mul_lo_u32 v132, v131, s[sgprStrideC1J]          //  offset 1
v_mul_lo_u32 v133, v131, s[sgprStrideD1J]          //  offset 1
v_and_b32 v135, 1, v134                            // v135 = v134 % 2
v_lshlrev_b32 v135, 4, v135                        // wave coordination offset 0
v_and_b32 v130, 63, v[vgprSerial]                  // v130 = v[vgprSerial] % 64
v_lshrrev_b32 v130, 4, v130                        // 130 = 130 / 16
v_lshlrev_b32 v130, 2, v130                        // thread0 * continuous_output
v_add_lshl_u32 v130, v135, v130, 0                 // coordination 0 = vwA *(wave_id0 + tid0)
s_mul_i32 s38, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v130, s38, v130                          // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
s_mul_i32 s38, 64, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v131, s38, v131                          // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1
label_PLSIN_coordsValid_1:

/******************************************/
/* Global Write Elements                  */
/******************************************/
s_waitcnt lgkmcnt(0)                               // wait for 40 bytes of kern args.

/* hoisted 16bit dwordx4 store lane math (wave-invariant, once per store) */
v_and_b32 v147, 63, v[vgprSerial]                  // lane_id = Serial & (WS-1)
v_lshrrev_b32 v147, 4, v147                        // lane_group = lane_id >> 4
v_lshlrev_b32 v147, 3, v147                        // vgprLaneGroupDelta = lane_group * 8
v_lshrrev_b32 v146, 3, v147                        // lane_group = vgprLaneGroupDelta >> 3
v_and_b32 v146, 1, v146                            // lane_group & 1
v_mul_lo_u32 v146, v146, 24                        // (lane_group&1)*12 rows = permlane16 row-byte delta
label_GW_B0_GSU1_1:
label_GW_B0_FD0_GSU1_1:
label_GW_B0_FD0_VW4_GSU1_Then_1:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4); (2,0,0,0:vw4); (3,0,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_lshl_u32 v134, v133, v130, 1                 // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=130, coord0Vgpr=130 (multiple bpe)

/* apply mask, calc new C and issue writes */

/* permlane16 row-byte delta already hoisted out of the batch preamble */

/* 16bit dwordx4: lane_group*8 already hoisted out of the batch preamble */
v_mov_b32 v[vgprValuC+16], v28                     // copy MI out reg to vreg[0]
v_mov_b32 v[vgprValuC+17], v29                     // copy MI out reg to vreg[1]
v_mov_b32 v[vgprValuC+18], v30                     // copy MI out reg to vreg[2]
v_mov_b32 v[vgprValuC+19], v31                     // copy MI out reg to vreg[3]

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+16], v[vgprValuC+17] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+18], v[vgprValuC+19] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
v_mov_b32 v[vgprValuC+20], v32                     // copy MI out reg to vreg[4]
v_mov_b32 v[vgprValuC+21], v33                     // copy MI out reg to vreg[5]
v_mov_b32 v[vgprValuC+22], v34                     // copy MI out reg to vreg[6]
v_mov_b32 v[vgprValuC+23], v35                     // copy MI out reg to vreg[7]
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
v_mov_b32 v[vgprValuC+24], v36                     // copy MI out reg to vreg[8]
v_mov_b32 v[vgprValuC+25], v37                     // copy MI out reg to vreg[9]
v_mov_b32 v[vgprValuC+26], v38                     // copy MI out reg to vreg[10]
v_mov_b32 v[vgprValuC+27], v39                     // copy MI out reg to vreg[11]
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
v_mov_b32 v[vgprValuC+28], v40                     // copy MI out reg to vreg[12]
v_mov_b32 v[vgprValuC+29], v41                     // copy MI out reg to vreg[13]
v_mov_b32 v[vgprValuC+30], v42                     // copy MI out reg to vreg[14]
v_mov_b32 v[vgprValuC+31], v43                     // copy MI out reg to vreg[15]
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+28], v[vgprValuC+29] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+30], v[vgprValuC+31] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
label_subtile_skip_orphan_N0_end_1:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_skip_orphan_N1_end_1:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_skip_orphan_N2_end_1:  /// end of N group blockIdxN=2 (M cbranch target)
label_subtile_skip_orphan_N3_end_1:  /// end of N group blockIdxN=3 (M cbranch target)
label_subtile_all_stores_end_1:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End_1                            // jump to end
label_GW_End_1:
.set sgprSrdD, UNDEF
.set sgprBiasStride, UNDEF
.set sgprBiasType, UNDEF
.set sgprAddressBias, UNDEF
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprAddressScaleB, UNDEF
.set sgprAddressScaleA, UNDEF
// PostLoopStoreInNll: FUSED done, skip PLAIN NLL + exit paths -> label_SkipPostLoopStore (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipPostLoopStore, 4          // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipPostLoopStore
label_NLL_C1_PlainNLL:
/* NLL_C1 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v124, v20, v124                      // compact scale lane-byte selector
v_lshrrev_b32 v125, v20, v125                      // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v124, v128 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v124, v128 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v124, v129 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v124, v129 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v125, v128 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v125, v128 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v21, v21, v22
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v125, v129 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v24, v24, v25
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v125, v129 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* NLL_C1 end */
label_NLL_C1_PostFusedNLL:
// skip other exit paths (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipToEnd, 4                  // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipToEnd
label_ExitC0:
/* NGLL_C0 */

/* PostLoopStoreInNll front guard: FUSED iff (no tail) && beta==0 && full-tile, else PLAIN */

/* Fused-store guard: FULL eligibility hoisted (no-tail && beta==0 && full-tile(M,N) && SK-owner && alpha==1 && SAV==null) -> PostLoopFusedStore, else -> label_NGLL_C0_PlainNGLL */
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 1          // fused guard: hoisted full eligibility == 1?
s_cbranch_scc1 label_NoBranch_26                   // Only branch on scc0
// not eligible -> not fused (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_NGLL_C0_PlainNGLL, 4          // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_NGLL_C0_PlainNGLL
label_NoBranch_26:
/* NGLL_C0_PostLoopInitInNGLL */
/* NGLL_C0_INIT start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v124, v20, v124                      // compact scale lane-byte selector
v_lshrrev_b32 v125, v20, v125                      // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v124, v128 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
/* computeStoreVgprs */
v_lshrrev_b32 v134, 6, v[vgprSerial]               // 134 = Serial / 64
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v124, v128 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
v_lshrrev_b32 v135, 1, v134                        // 135 = 134 / 2
v_lshlrev_b32 v131, 6, v135                        // wave coordination offset 1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v124, v129 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
v_and_b32 v135, 15, v[vgprSerial]                  // v135 = v[vgprSerial] % 16
v_add_lshl_u32 v131, v135, v131, 0                 // coordination 1 = vwB *(wave_id1 + tid1)
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Scale SRD update: MXSA += 8 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 8        // MXSA: advance SRD by 8 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], 8    // shrink num_records in lock-step with base advance
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v124, v129 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
v_mul_lo_u32 v132, v131, s[sgprStrideC1J]          //  offset 1
v_mul_lo_u32 v133, v131, s[sgprStrideD1J]          //  offset 1
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v125, v128 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
v_and_b32 v135, 1, v134                            // v135 = v134 % 2
v_lshlrev_b32 v135, 4, v135                        // wave coordination offset 0
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v21, v21, v22
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v24, v24, v25
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v125, v128 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
v_and_b32 v130, 63, v[vgprSerial]                  // v130 = v[vgprSerial] % 64
v_lshrrev_b32 v130, 4, v130                        // 130 = 130 / 16
ds_read_b32 v26, v20 offset:0                      // aligned compact K-half scale group
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v27, v20 offset:4                      // aligned compact K-half scale group
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v125, v129 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
v_lshlrev_b32 v130, 2, v130                        // thread0 * continuous_output
v_add_lshl_u32 v130, v135, v130, 0                 // coordination 0 = vwA *(wave_id0 + tid0)
ds_read_b32 v126, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b32 v127, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v125, v129 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
s_mul_i32 s38, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v130, s38, v130                          // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
/* NGLL_C0_INIT end */
s_mul_i32 s38, 64, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v131, s38, v131                          // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1
s_branch label_NGLL_C0_PostInitNGLL                // PostLoopStoreInNll: PostLoopInitInNGLL done, skip plainNGLL
label_NGLL_C0_PlainNGLL:
/* NGLL_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v124, v20, v124                      // compact scale lane-byte selector
v_lshrrev_b32 v125, v20, v125                      // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v124, v128 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v124, v128 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
s_add_u32 s[sgprSrdA], s[sgprSrdA], 256            // A: advance SRD by 256 bytes
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v124, v129 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Scale SRD update: MXSA += 8 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 8        // MXSA: advance SRD by 8 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], 8    // shrink num_records in lock-step with base advance
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v124, v129 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v125, v128 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v21, v21, v22
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v24, v24, v25
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v125, v128 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
ds_read_b32 v26, v20 offset:0                      // aligned compact K-half scale group
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b32 v27, v20 offset:4                      // aligned compact K-half scale group
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v125, v129 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
ds_read_b32 v126, v24 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b32 v127, v24 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v125, v129 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* NGLL_C0 end */
label_NGLL_C0_PostInitNGLL:
label_SkipToNLL:
/* NLL_C0 */

/* PostLoopStoreInNll front guard: FUSED iff (no tail) && beta==0 && full-tile, else PLAIN */

/* Fused-store guard: FULL eligibility hoisted (no-tail && beta==0 && full-tile(M,N) && SK-owner && alpha==1 && SAV==null) -> PostLoopFusedStore, else -> label_NLL_C0_PlainNLL */
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 1          // fused guard: hoisted full eligibility == 1?
s_cbranch_scc1 label_NoBranch_28                   // Only branch on scc0
// not eligible -> not fused (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_NLL_C0_PlainNLL, 4            // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_NLL_C0_PlainNLL
label_NoBranch_28:
/* NLL_C0_FUSED start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v26, v20, v26                        // compact scale lane-byte selector
v_lshrrev_b32 v27, v20, v27                        // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v26, v126 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
.set sgprSrdD, 64
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v26, v126 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_nop 1                                            // alpha >= numSgprPreload, wait for kern args before
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v26, v127 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v26, v127 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
s_cmp_eq_u32 s38, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_RegularSrdInitializationDFused3
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmSrdInitiationDFused3 // Parallel Reduction for General Batched GEMM, Srd initialized to workspace
label_RegularSrdInitializationDFused3:  /// Regular SRD initialization for non-General Batched GEMM for D
s_mov_b64 s[sgprSrdD+0:sgprSrdD+0+1], s[sgprAddressD+0:sgprAddressD+0+1] // init SRD base address
s_branch label_GeneralBatchedGemmSrdInitiationDFused3_End
label_GeneralBatchedGemmSrdInitiationDFused3:  /// Handling General Batched GEMM SRD initialization
s_mov_b64 s[sgprSrdD+0:sgprSrdD+0+1], 0            // init SRD to 0
label_GeneralBatchedGemmSrdInitiationDFused3_End:  /// End of handling General Batched GEMM SRD initialization
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v27, v126 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_mov_b32 s[sgprSrdD+2], BufferOOB
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v27, v126 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_mov_b32 s[sgprSrdD+3], Srd127_96                 // Set bits 127_96 in post-loop SRD
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v21, v21, v22
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v27, v127 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]

/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v24, v24, v25
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v27, v127 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]

/* NLL_C0_FUSED end */
s_mul_i32 s76, MT1, s[sgprWorkGroup1]              // <- wg1*MT1
s_mul_hi_u32 s75, s76, s[sgprStrideD1J]            // ScaleD s76 by Stride
s_mul_i32 s74, s76, s[sgprStrideD1J]               // ScaleD s76 by Stride
s_lshl_b64 s[74:75], s[74:75], 1                   // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // add hi to SRD

s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
/* PostLoopStoreInNll 4d-3a: beta0/NonEdge D store inside FUSED NLL */
.set vgprValuC, 136
.set sgprAddressScaleA, 40
.set sgprAddressScaleB, 42
.set sgprAddressScaleAlphaVec, 56
.set sgprAddressBias, 60
.set sgprBiasType, 62
.set sgprBiasStride, 63
/* Check if custom structure pointer is null */
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s38, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalEpilogueStruct_2  // branch if ArgType == 2
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 160 // 160
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 176 // 176
s_load_dwordx4 s[60:63], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_branch label_LoadExternalEpilogueStructEnd_2
label_LoadExternalEpilogueStruct_2:
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 216 // 216
s_load_dwordx4 s[60:63], s[sgprKernArgAddress:sgprKernArgAddress+1], 224 // 224
label_LoadExternalEpilogueStructEnd_2:
s_cmp_eq_u32 s38, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadDFused3
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmLoadDFused3
label_StridedBatchedGemmLoadDFused3:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s75, s[sgprWorkGroup2], s[sgprStrideDK] // ScaleD s[sgprWorkGroup2] by Stride
s_mul_i32 s74, s[sgprWorkGroup2], s[sgprStrideDK]  // ScaleD s[sgprWorkGroup2] by Stride
s_lshl_b64 s[74:75], s[74:75], 1                   // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // add hi to SRD
s_branch label_GeneralBatchedGemmLoadDFused3_End
label_GeneralBatchedGemmLoadDFused3:  /// Computing the Batch Matrix's base address for General Batched GEMM
s_mul_i32 s74, 8, s[sgprWorkGroup2]                // Compute stride in bytes into Pointer Array
s_add_u32 s74, s74, s[sgprAddressD+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s75, s[sgprAddressD+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[74:75], s[74:75], 0               // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for the Matrix Address Load from the Pointer Array
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // Offsetting within the Batch Matrix [Lower half of address]
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // Offsetting within the Batch Matrix [Higher half of address]
s_load_dwordx2 s[74:75], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xc8 // Load batchOffsetD from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // Add matrix address to SRD (low)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s75       // Add matrix address to SRD (high)
label_GeneralBatchedGemmLoadDFused3_End:  /// End of label GeneralBatchedGemmLoadDFused3

s_waitcnt 0                                        // PostLoopStoreInNll: drain NLL DS/global traffic before fused store
/* PostLoopStoreInNll init-hoist: reuse coord0/1/coutRowPtrD from PostLoopInitInNGLL */

/* PLSIN numIter<PGR: refill hoisted store coords when NGLL was skipped */
s_lshr_b32 s38, s[sgprSizesSum+0], 0x8             // numIter = SizesSum / DepthU
s_cmp_ge_u32 s38, 2                                // numIter >= PGR? (NGLL ran -> hoisted coords valid)
s_cbranch_scc1 label_PLSIN_coordsValid_2           // coords already computed by NGLL init-hoist -> skip recompute
/* computeStoreVgprs */
v_lshrrev_b32 v134, 6, v[vgprSerial]               // 134 = Serial / 64
v_lshrrev_b32 v135, 1, v134                        // 135 = 134 / 2
v_lshlrev_b32 v131, 6, v135                        // wave coordination offset 1
v_and_b32 v135, 15, v[vgprSerial]                  // v135 = v[vgprSerial] % 16
v_add_lshl_u32 v131, v135, v131, 0                 // coordination 1 = vwB *(wave_id1 + tid1)
v_mul_lo_u32 v132, v131, s[sgprStrideC1J]          //  offset 1
v_mul_lo_u32 v133, v131, s[sgprStrideD1J]          //  offset 1
v_and_b32 v135, 1, v134                            // v135 = v134 % 2
v_lshlrev_b32 v135, 4, v135                        // wave coordination offset 0
v_and_b32 v130, 63, v[vgprSerial]                  // v130 = v[vgprSerial] % 64
v_lshrrev_b32 v130, 4, v130                        // 130 = 130 / 16
v_lshlrev_b32 v130, 2, v130                        // thread0 * continuous_output
v_add_lshl_u32 v130, v135, v130, 0                 // coordination 0 = vwA *(wave_id0 + tid0)
s_mul_i32 s38, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v130, s38, v130                          // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
s_mul_i32 s38, 64, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v131, s38, v131                          // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1
label_PLSIN_coordsValid_2:

/******************************************/
/* Global Write Elements                  */
/******************************************/
s_waitcnt lgkmcnt(0)                               // wait for 40 bytes of kern args.

/* hoisted 16bit dwordx4 store lane math (wave-invariant, once per store) */
v_and_b32 v147, 63, v[vgprSerial]                  // lane_id = Serial & (WS-1)
v_lshrrev_b32 v147, 4, v147                        // lane_group = lane_id >> 4
v_lshlrev_b32 v147, 3, v147                        // vgprLaneGroupDelta = lane_group * 8
v_lshrrev_b32 v146, 3, v147                        // lane_group = vgprLaneGroupDelta >> 3
v_and_b32 v146, 1, v146                            // lane_group & 1
v_mul_lo_u32 v146, v146, 24                        // (lane_group&1)*12 rows = permlane16 row-byte delta
label_GW_B0_GSU1_2:
label_GW_B0_FD0_GSU1_2:
label_GW_B0_FD0_VW4_GSU1_Then_2:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4); (2,0,0,0:vw4); (3,0,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_lshl_u32 v134, v133, v130, 1                 // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=130, coord0Vgpr=130 (multiple bpe)

/* apply mask, calc new C and issue writes */

/* permlane16 row-byte delta already hoisted out of the batch preamble */

/* 16bit dwordx4: lane_group*8 already hoisted out of the batch preamble */
v_mov_b32 v[vgprValuC+16], v28                     // copy MI out reg to vreg[0]
v_mov_b32 v[vgprValuC+17], v29                     // copy MI out reg to vreg[1]
v_mov_b32 v[vgprValuC+18], v30                     // copy MI out reg to vreg[2]
v_mov_b32 v[vgprValuC+19], v31                     // copy MI out reg to vreg[3]

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+16], v[vgprValuC+17] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+18], v[vgprValuC+19] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
v_mov_b32 v[vgprValuC+20], v32                     // copy MI out reg to vreg[4]
v_mov_b32 v[vgprValuC+21], v33                     // copy MI out reg to vreg[5]
v_mov_b32 v[vgprValuC+22], v34                     // copy MI out reg to vreg[6]
v_mov_b32 v[vgprValuC+23], v35                     // copy MI out reg to vreg[7]
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
v_mov_b32 v[vgprValuC+24], v36                     // copy MI out reg to vreg[8]
v_mov_b32 v[vgprValuC+25], v37                     // copy MI out reg to vreg[9]
v_mov_b32 v[vgprValuC+26], v38                     // copy MI out reg to vreg[10]
v_mov_b32 v[vgprValuC+27], v39                     // copy MI out reg to vreg[11]
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
v_mov_b32 v[vgprValuC+28], v40                     // copy MI out reg to vreg[12]
v_mov_b32 v[vgprValuC+29], v41                     // copy MI out reg to vreg[13]
v_mov_b32 v[vgprValuC+30], v42                     // copy MI out reg to vreg[14]
v_mov_b32 v[vgprValuC+31], v43                     // copy MI out reg to vreg[15]
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v144, 15, v[vgprSerial]                  // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v145, v144, s[sgprStrideD1J]          // col_in_wave * StrideD1J
v_lshlrev_b32 v144, 1, v145                        // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v144, v144, v147                         // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v144, v144, s74                          // vaddr += wg0_M_off
v_lshrrev_b32 v145, 6, v[vgprSerial]               // waveId = Serial >> 6
v_and_b32 v145, 1, v145                            // waveId0 = waveId & 1
s_mov_b32 s74, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v145, v145, s74                       // wave_M_off = waveId0 * 32
v_add_u32 v144, v144, v145                         // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v142, v[vgprValuC+28], v[vgprValuC+29] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v143, v[vgprValuC+30], v[vgprValuC+31] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[142:143], v144, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
label_subtile_skip_orphan_N0_end_2:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_skip_orphan_N1_end_2:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_skip_orphan_N2_end_2:  /// end of N group blockIdxN=2 (M cbranch target)
label_subtile_skip_orphan_N3_end_2:  /// end of N group blockIdxN=3 (M cbranch target)
label_subtile_all_stores_end_2:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End_2                            // jump to end
label_GW_End_2:
.set sgprSrdD, UNDEF
.set sgprBiasStride, UNDEF
.set sgprBiasType, UNDEF
.set sgprAddressBias, UNDEF
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprAddressScaleB, UNDEF
.set sgprAddressScaleA, UNDEF
// PostLoopStoreInNll: FUSED done, skip PLAIN NLL + exit paths -> label_SkipPostLoopStore (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipPostLoopStore, 4          // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipPostLoopStore
label_NLL_C0_PlainNLL:
/* NLL_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v26, v20, v26                        // compact scale lane-byte selector
v_lshrrev_b32 v27, v20, v27                        // compact scale lane-byte selector
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[60:67], v[28:31], v26, v126 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[52:55], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[1, 1] subIterK=0 read=1
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[68:75], v[32:35], v26, v126 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[2, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[2, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[76:83], v[36:39], v26, v127 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[3, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[84:91], v[40:43], v26, v127 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[52:59], v[92:99], v[28:31], v27, v126 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[52:59], v[100:107], v[32:35], v27, v126 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v21, v21, v22
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[52:59], v[108:115], v[36:39], v27, v127 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v24, v24, v25
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[52:59], v[116:123], v[40:43], v27, v127 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* NLL_C0 end */
label_NLL_C0_PostFusedNLL:
label_SkipToEnd:

// numIterL = LOCAL_SPLITU * min(sizeL % LOCAL_DEPTHU, DEPTHU / LOCAL_SPLITU)
s_and_b32 s[sgprLoopCounterL], 255, s[sgprSizesSum+0] // s[sgprLoopCounterL] = s[sgprSizesSum+0] % 256
v_readfirstlane_b32 s38, v1
s_cmp_lt_u32 s[sgprStreamKLocalEnd], s38           // Check if WG processes final iteration of tile
s_cmov_b32 s[sgprLoopCounterL], 0                  // This WG not completing tile
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // numIterL == 0
s_mov_b32 s[sgprOrigLoopCounter], 0                // repurpose to count each localRead increment
s_cbranch_scc1 label_SkipTailLoopL                 // skip to end of tail loop b/c numIter==0

/* Tighten Srd{A,B}+2 for tail loop: -= (DepthU - roundUp(K_rem,1)) * bpe (* K-row stride when TLU=1) */
s_sub_u32 s56, 256, s[sgprLoopCounterL]            // delta_K = DepthU - K_rem
s_lshl_b32 s57, s56, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdA+2], s[sgprSrdA+2], s57        // SrdA+2 -= delta_bytes (tail-loop tight)
s_lshl_b32 s57, s56, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdB+2], s[sgprSrdB+2], s57        // SrdB+2 -= delta_bytes (tail-loop tight)
/* TAILLOOP */
v_and_b32 v86, 63, v[vgprSerial]                   // tail_kReg = Serial & 63 (Serial % 64)
v_lshrrev_b32 v86, 4, v86                          // tail_kReg >>= 4 (tail_kReg / 16)
v_lshlrev_b32 v87, 5, v86                          // laneK_0 = tail_kReg << 5 (tail_kReg * 32)
v_sub_i32 v88, s[sgprLoopCounterL], v87            // diff = rem - laneK_0 (shared across all subIterK)
/* TAILLOOP start */
/* partition=0 subIterK=0 */
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3968
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4992
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8064
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10112
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s13 offen offset:128 lds // grBaseId = 5, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6144
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 3, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14208
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 7, i= 0
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v19, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0                                            // gfx950 pilot M0 issue spacing
buffer_load_dwordx4 v23, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* partition=0 subIterK=1 */
ds_read_b128 v[44:47], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[52:55], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[56:59], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
v_and_b32 v20, 0xfffffffc, v21
ds_read_b32 v26, v20 offset:0                      // aligned compact K-half scale group
ds_read_b32 v27, v20 offset:4                      // aligned compact K-half scale group
ds_read_b32 v84, v24 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
ds_read_b32 v85, v24 offset:256                    // scaleMXSB[group1,K=0]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v20, 3, v21
v_lshlrev_b32 v20, 3, v20
v_lshrrev_b32 v26, v20, v26                        // compact scale lane-byte selector
v_lshrrev_b32 v27, v20, v27                        // compact scale lane-byte selector
v_cmp_lt_i32 s[38:39], v88, 1                      // mask: diff < 1 (laneK_0 >= rem)
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v86, -1, 0, s[38:39]                 // mask = (diff < 1) ? 0 : -1
v_and_b32 v26, v26, v86                            // mask scale vgpr (reuse A/B mask, subIterK=0)
v_and_b32 v27, v27, v86                            // mask scale vgpr (reuse A/B mask, subIterK=0)
v_and_b32 v84, v84, v86                            // mask scale vgpr (reuse A/B mask, subIterK=0)
v_and_b32 v85, v85, v86                            // mask scale vgpr (reuse A/B mask, subIterK=0)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[52:59], v[28:31], v26, v84 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[60:67], v[32:35], v26, v84 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[68:75], v[36:39], v26, v85 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[76:83], v[40:43], v26, v85 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
s_mov_b32 s38, 0x80                                // stage literal 128 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s38              // LoopCounter LE 128?
s_cbranch_scc0 label_NoBranch_30                   // Only branch on scc1
// early-exit tail after subIterK=0 (no valid K left) (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipTailLoopL, 4              // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipTailLoopL
label_NoBranch_30:
/* partition=0 subIterK=2 */
ds_read_b128 v[44:47], v10 offset:4096             // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:4096             // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v15 offset:8192             // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v17 offset:8192             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:10240            // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:10240            // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:12288            // SubtileB[2, 1] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:12288            // SubtileB[2, 1] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:14336            // SubtileB[3, 1] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:14336            // SubtileB[3, 1] subIterK=0 read=1
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_mov_b32 s56, 0x81                                // stage literal 129 (non-inline)
v_cmp_lt_i32 s[38:39], v88, s56                    // mask: diff < 129 (laneK_1 >= rem)
s_nop 1                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v86, -1, 0, s[38:39]                 // mask = (diff < 129) ? 0 : -1
v_and_b32 v26, v26, v86                            // mask scale vgpr (reuse A/B mask, subIterK=1)
v_and_b32 v27, v27, v86                            // mask scale vgpr (reuse A/B mask, subIterK=1)
v_and_b32 v84, v84, v86                            // mask scale vgpr (reuse A/B mask, subIterK=1)
v_and_b32 v85, v85, v86                            // mask scale vgpr (reuse A/B mask, subIterK=1)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[44:51], v[52:59], v[28:31], v27, v84 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 v[32:35], v[44:51], v[60:67], v[32:35], v27, v84 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 v[36:39], v[44:51], v[68:75], v[36:39], v27, v85 op_sel:[0,0] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 v[40:43], v[44:51], v[76:83], v[40:43], v27, v85 op_sel:[0,1] op_sel_hi:[0,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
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
.set sgprSubtileMGuard, 13
.set sgprSubtileNGuard, 14
/*  ===============================================================  */
/*  =================== Start of post-loop code ===================  */
/*  ===============================================================  */
/* ValuC range: [28-44),  */
.set vgprValuC, 28
label_Summation_End_32:
.set sgprLoopCounterL, UNDEF
.set sgprOrigLoopCounter, UNDEF
.set sgprSrdA, UNDEF
.set sgprMxfp8EarlyA, UNDEF
.set sgprSrdB, UNDEF
.set sgprSrdMXSA, UNDEF
.set sgprSrdMXSB, UNDEF
/* load store sgprs */
.set sgprAddressScaleA, 72
.set sgprAddressScaleB, 74
.set sgprAddressScaleAlphaVec, 76
.set sgprAddressBias, 78
.set sgprBiasType, 80
.set sgprBiasStride, 81
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 1          // PostLoopStoreInNll: fused owner already loaded store kernargs?
s_cbranch_scc1 label_SkipStoreSgprLoad             // PostLoopStoreInNll: skip redundant store-kernarg reload for fused owner
/* Check if custom structure pointer is null */
s_and_b32 s8, s[sgprArgType], 0xff                 // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s8, 2                                 // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalEpilogueStruct_3  // branch if ArgType == 2
s_load_dwordx8 s[72:79], s[sgprKernArgAddress:sgprKernArgAddress+1], 160 // 160
s_load_dwordx2 s[80:81], s[sgprKernArgAddress:sgprKernArgAddress+1], 192 // 192
s_branch label_LoadExternalEpilogueStructEnd_3
label_LoadExternalEpilogueStruct_3:
s_load_dwordx4 s[72:75], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_load_dwordx4 s[76:79], s[sgprKernArgAddress:sgprKernArgAddress+1], 216 // 216
s_load_dwordx2 s[80:81], s[sgprKernArgAddress:sgprKernArgAddress+1], 232 // 232
label_LoadExternalEpilogueStructEnd_3:
label_SkipStoreSgprLoad:
.set sgprSrdC, 60
.set sgprSrdD, 40
.set sgprSrdScaleAlphaVec, 64
.set sgprSrdBias, 84

/* Mapping of Acc register -> C Vgpr register */

/* Multiply MI out register with Alpha -> C Vgpr register */

/* Fused-store guard: FULL eligibility hoisted (no-tail && beta==0 && full-tile(M,N) && SK-owner && alpha==1 && SAV==null) -> PostLoopFusedStore, else -> label_DoPostLoopStore */
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 1          // fused guard: hoisted full eligibility == 1?
s_cbranch_scc0 label_DoPostLoopStore               // not eligible -> not fused

/* FUSED NLL already stored D -> skip redundant post-loop store-init + store */
s_branch label_SkipPostLoopStore
label_DoPostLoopStore:
s_nop 1                                            // alpha >= numSgprPreload, wait for kern args before
s_and_b32 s8, s[sgprArgType], 0xff                 // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s8, 3                                 // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_RegularSrdInitializationD
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmSrdInitiationD // Parallel Reduction for General Batched GEMM, Srd initialized to workspace
label_RegularSrdInitializationD:  /// Regular SRD initialization for non-General Batched GEMM for D
s_mov_b64 s[sgprSrdD+0:sgprSrdD+0+1], s[sgprAddressD+0:sgprAddressD+0+1] // init SRD base address
s_branch label_GeneralBatchedGemmSrdInitiationD_End
label_GeneralBatchedGemmSrdInitiationD:  /// Handling General Batched GEMM SRD initialization
s_mov_b64 s[sgprSrdD+0:sgprSrdD+0+1], 0            // init SRD to 0
label_GeneralBatchedGemmSrdInitiationD_End:  /// End of handling General Batched GEMM SRD initialization
s_mov_b32 s[sgprSrdD+2], BufferOOB
s_mov_b32 s[sgprSrdD+3], Srd127_96                 // Set bits 127_96 in post-loop SRD

s_and_b32 s8, s[sgprArgType], 0xff                 // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s8, 3                                 // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_RegularSrdInitializationC
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmSrdInitiationC // Parallel Reduction for General Batched GEMM, Srd initialized to workspace
label_RegularSrdInitializationC:  /// Regular SRD initialization for non-General Batched GEMM for C
s_mov_b64 s[sgprSrdC+0:sgprSrdC+0+1], s[sgprAddressC+0:sgprAddressC+0+1] // init SRD base address
s_branch label_GeneralBatchedGemmSrdInitiationC_End
label_GeneralBatchedGemmSrdInitiationC:  /// Handling General Batched GEMM SRD initialization
s_mov_b64 s[sgprSrdC+0:sgprSrdC+0+1], 0            // init SRD to 0
label_GeneralBatchedGemmSrdInitiationC_End:  /// End of handling General Batched GEMM SRD initialization
s_mov_b32 s[sgprSrdC+2], BufferOOB
s_mov_b32 s[sgprSrdC+3], Srd127_96                 // Set bits 127_96 in post-loop SRD

s_mov_b32 s8, 1
s_mov_b32 s9, 1
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_BPEDone                       // If synchronizer, use regular output BPE
v_readfirstlane_b32 s15, v6
s_cmp_eq_u32 s15, 1                                // split == 1 ?
s_cbranch_scc1 label_BPEDone                       // If split == 1, use reguler output BPE
s_mov_b32 s8, 1
s_mov_b32 s9, 2
label_BPEDone:

s_mul_i32 s58, MT1, s[sgprWorkGroup1]              // <- wg1*MT1
s_mul_hi_u32 s57, s58, s[sgprStrideC1J]            // ScaleC s58 by Stride
s_mul_i32 s56, s58, s[sgprStrideC1J]               // ScaleC s58 by Stride
s_lshl_b64 s[56:57], s[56:57], s8                  // scale by bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s56        // add lo to SRD
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s57       // add hi to SRD
s_mul_hi_u32 s57, s58, s[sgprStrideD1J]            // ScaleD s58 by Stride
s_mul_i32 s56, s58, s[sgprStrideD1J]               // ScaleD s58 by Stride
s_lshl_b64 s[56:57], s[56:57], s9                  // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s56        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s57       // add hi to SRD

s_and_b32 s15, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s15, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadC
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmLoadC
label_StridedBatchedGemmLoadC:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s57, s[sgprWorkGroup2], s[sgprStrideCK] // ScaleC s[sgprWorkGroup2] by Stride
s_mul_i32 s56, s[sgprWorkGroup2], s[sgprStrideCK]  // ScaleC s[sgprWorkGroup2] by Stride
s_lshl_b64 s[56:57], s[56:57], s8                  // scale by bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s56        // add lo to SRD
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s57       // add hi to SRD
s_branch label_GeneralBatchedGemmLoadC_End
label_GeneralBatchedGemmLoadC:  /// Computing the Batch Matrix's base address for General Batched GEMM
s_mul_i32 s56, 8, s[sgprWorkGroup2]                // Compute stride in bytes into Pointer Array
s_add_u32 s56, s56, s[sgprAddressC+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s57, s[sgprAddressC+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[56:57], s[56:57], 0               // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for the Matrix Address Load from the Pointer Array
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s56        // Offsetting within the Batch Matrix [Lower half of address]
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s57       // Offsetting within the Batch Matrix [Higher half of address]
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xd0 // Load batchOffsetC from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s56        // Add matrix address to SRD (low)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s57       // Add matrix address to SRD (high)
label_GeneralBatchedGemmLoadC_End:  /// End of label GeneralBatchedGemmLoadC
s_and_b32 s15, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s15, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadD
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmLoadD
label_StridedBatchedGemmLoadD:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s57, s[sgprWorkGroup2], s[sgprStrideDK] // ScaleD s[sgprWorkGroup2] by Stride
s_mul_i32 s56, s[sgprWorkGroup2], s[sgprStrideDK]  // ScaleD s[sgprWorkGroup2] by Stride
s_lshl_b64 s[56:57], s[56:57], s9                  // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s56        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s57       // add hi to SRD
s_branch label_GeneralBatchedGemmLoadD_End
label_GeneralBatchedGemmLoadD:  /// Computing the Batch Matrix's base address for General Batched GEMM
s_mul_i32 s56, 8, s[sgprWorkGroup2]                // Compute stride in bytes into Pointer Array
s_add_u32 s56, s56, s[sgprAddressD+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s57, s[sgprAddressD+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[56:57], s[56:57], 0               // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for the Matrix Address Load from the Pointer Array
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s56        // Offsetting within the Batch Matrix [Lower half of address]
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s57       // Offsetting within the Batch Matrix [Higher half of address]
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xc8 // Load batchOffsetD from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s56        // Add matrix address to SRD (low)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s57       // Add matrix address to SRD (high)
label_GeneralBatchedGemmLoadD_End:  /// End of label GeneralBatchedGemmLoadD

s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_SK_SplitSrd                   // Skip this block if using single-kernel stream-k fixup
v_readfirstlane_b32 s15, v6
s_cmp_eq_u32 s15, 1                                // split == 1 ?
s_cbranch_scc1 label_SK_SplitSrd                   // branch if split == 1
// Split Output Buffer offset: Free0 + (Free1-1)*StrideC1J + (Free2-1)*StrideCK * SplitIdx * bpe%s
s_mul_hi_u32 s57, s[sgprSizesFree+0], s[sgprSkPartialIdx] // Free0
s_mul_i32 s56, s[sgprSizesFree+0], s[sgprSkPartialIdx] // Free0
s_sub_u32 s58, s[sgprSizesFree+1], 1               // Free1
s_mul_i32 s58, s58, s[sgprSkPartialIdx]            // Free1
s_mul_hi_u32 s59, s58, s[sgprStrideC1J]            // Free1
s_mul_i32 s58, s58, s[sgprStrideC1J]               // Free1
s_add_u32 s56, s56, s58                            // Free1
s_addc_u32 s57, s57, s59                           // Free1
s_sub_u32 s58, s[sgprSizesFree+2], 1               // Free2
s_mul_i32 s58, s58, s[sgprSkPartialIdx]            // Free2
s_mul_hi_u32 s59, s58, s[sgprStrideCK]             // Free2
s_mul_i32 s58, s58, s[sgprStrideCK]                // Free2
s_add_u32 s56, s56, s58                            // Free2
s_addc_u32 s57, s57, s59                           // Free2
s_lshl_b64 s[56:57], s[56:57], 2                   // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s56        // add lo GSU offset to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s57       // add hi GSU offset to SRD
label_SK_SplitSrd:

/* not-LocalSplitU: global write indices */
/* computeStoreVgprs */
v_lshrrev_b32 v12, 6, v[vgprSerial]                // 12 = Serial / 64
v_lshrrev_b32 v13, 1, v12                          // 13 = 12 / 2
v_lshlrev_b32 v9, 6, v13                           // wave coordination offset 1
v_and_b32 v13, 15, v[vgprSerial]                   // v13 = v[vgprSerial] % 16
v_add_lshl_u32 v9, v13, v9, 0                      // coordination 1 = vwB *(wave_id1 + tid1)
v_mul_lo_u32 v10, v9, s[sgprStrideC1J]             //  offset 1
v_mul_lo_u32 v11, v9, s[sgprStrideD1J]             //  offset 1
v_and_b32 v13, 1, v12                              // v13 = v12 % 2
v_lshlrev_b32 v13, 4, v13                          // wave coordination offset 0
v_and_b32 v8, 63, v[vgprSerial]                    // v8 = v[vgprSerial] % 64
v_lshrrev_b32 v8, 4, v8                            // 8 = 8 / 16
v_lshlrev_b32 v8, 2, v8                            // thread0 * continuous_output
v_add_lshl_u32 v8, v13, v8, 0                      // coordination 0 = vwA *(wave_id0 + tid0)
s_mul_i32 s8, 32, s[sgprWorkGroup0]                // wgp0 * MT0
v_add_u32 v8, s8, v8                               // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
s_mul_i32 s8, 64, s[sgprWorkGroup1]                // wgp1 * MT1
v_add_u32 v9, s8, v9                               // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1

/******************************************/
/* Global Write Elements                  */
/******************************************/
s_waitcnt lgkmcnt(0)                               // wait for 40 bytes of kern args.
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GSU                           // Branch to stream-k store code
v_readfirstlane_b32 s8, v6
s_cmp_eq_u32 s8, 1                                 // split == 1 ?
s_cbranch_scc1 label_GSU                           // branch if split == 1
label_GW_B0_3:
// GSU0 reduction (deferred)
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s15, label_GW_B0_Deferred, 4             // target branch offset
s_add_u32 s8, s8, s15                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_B0_Deferred
/* ============================================================ */
/*  GSU0 reduction block deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_Deferred_Return:
// GSU0 done, skip to end
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_KernelEnd, 4                  // target branch offset
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_KernelEnd
label_GSU:
.set sgprAddressScaleA, 72
.set sgprAddressScaleB, 74
.set sgprAddressScaleAlphaVec, 76
.set sgprSrdScaleAlphaVec, 64
s_mov_b32 s8, 1.0                                  // init as 1
s_cmp_eq_u64 s[sgprAddressScaleA:sgprAddressScaleA+1], 0 // s[AddressScaleA] == 0 ?
s_cbranch_scc1 label_ScaleAValid                   // branch if s[AddressScaleA] == 0
s_load_dword s8, s[sgprAddressScaleA:sgprAddressScaleA+1], 0 // load scaleA
label_ScaleAValid:
s_mov_b32 s9, 1.0                                  // init as 1
s_cmp_eq_u64 s[sgprAddressScaleB:sgprAddressScaleB+1], 0 // s[AddressScaleB] == 0 ?
s_cbranch_scc1 label_ScaleBValid                   // branch if s[AddressScaleB] == 0
s_load_dword s9, s[sgprAddressScaleB:sgprAddressScaleB+1], 0 // load scaleB
label_ScaleBValid:
s_mov_b64 s[sgprSrdScaleAlphaVec+0:sgprSrdScaleAlphaVec+0+1], s[sgprAddressScaleAlphaVec+0:sgprAddressScaleAlphaVec+0+1] // init SRD base address
s_mov_b32 s[sgprSrdScaleAlphaVec+3], Srd127_96     // Set bits 127_96 in post-loop SRD
s_cmp_eq_u64 s[sgprAddressScaleAlphaVec+0:sgprAddressScaleAlphaVec+0+1], 0 // AddressScaleAlphaVec == 0 (null) ?
s_cselect_b32 s[sgprSrdScaleAlphaVec+2], 0, s[sgprSizeI] // num_records = (Address == 0) ? 0 : len

s_mul_i32 s[sgprSrdScaleAlphaVec+2], 0x4, s[sgprSrdScaleAlphaVec+2] // ScaleAlphaVec scaled by BPE
s_add_u32 s15, s[sgprWorkGroup2], 0x1
s_mul_i32 s15, s[sgprBiasStride], s15              // stride * (wg+1)
s_cmp_eq_u32 s15, 0                                // bias stride = 0?
s_cselect_b32 s15, s[sgprSizeI], s15
s_mov_b64 s[sgprSrdBias+0:sgprSrdBias+0+1], s[sgprAddressBias+0:sgprAddressBias+0+1] // init SRD base address
s_mov_b32 s[sgprSrdBias+3], Srd127_96              // Set bits 127_96 in post-loop SRD
s_cmp_eq_u64 s[sgprAddressBias+0:sgprAddressBias+0+1], 0 // AddressBias == 0 (null) ?
s_cselect_b32 s[sgprSrdBias+2], 0, s15             // num_records = (Address == 0) ? 0 : len

label_Load_Biasf32_0:
s_cmpk_lg_u32 s[sgprBiasType], 0                   // BiasType != 0
s_cbranch_scc1 label_Load_Biasbf16_0               // Branch if true

/******************************************/
/* Read vector to LDS                     */
/******************************************/
s_mul_i32 s15, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v16, s15, v[vgprSerial]                  // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x4, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s15, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v14, s15, v16                            // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v14, 0x2, v14                        // Global bias address scaled by BPE
v_lshlrev_b32 v15, 0x2, v16                        // Global scaleAlpha address scaled by BPE
s_mul_i32 s15, 64, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v16, s15, v[vgprSerial]                  // coord 1 = wgp1 * MT1 + thread offset
buffer_load_dword v12, v14, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0 // Load Bias
buffer_load_dword v13, v15, s[sgprSrdScaleAlphaVec:sgprSrdScaleAlphaVec+3], 0 offen offset:0 // Load ScaleAlphaVec
v_lshlrev_b32 v16, 0x2, v[vgprSerial]              // Local address scaled by BPE
s_barrier                                          // wait for all global loads.
s_waitcnt vmcnt(1)                                 // wait for global load
ds_write_b32 v16, v12 offset:0                     // store bias
v_cmp_gt_u32 s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1], s[sgprSrdScaleAlphaVec+2], 0 //  == 0 ?
s_waitcnt vmcnt(0)                                 // wait for global load
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v13, 1.0, v13, s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1] // 1. mul 1 if 0
ds_write_b32 v16, v13 offset:512                   // store scaleAlpha
s_branch label_Load_Bias_End                       // Branch to load bias end
label_Load_Biasbf16_0:
s_cmpk_lg_u32 s[sgprBiasType], 7                   // BiasType != 7
s_cbranch_scc1 label_Load_Bias_End                 // Branch if true

/******************************************/
/* Read vector to LDS                     */
/******************************************/
s_mul_i32 s15, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v16, s15, v[vgprSerial]                  // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x2, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s15, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v14, s15, v16                            // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v14, 0x1, v14                        // Global bias address scaled by BPE
v_lshlrev_b32 v15, 0x2, v16                        // Global scaleAlpha address scaled by BPE
s_mul_i32 s15, 64, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v16, s15, v[vgprSerial]                  // coord 1 = wgp1 * MT1 + thread offset
buffer_load_short_d16 v12, v14, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0 // Load Bias
buffer_load_dword v13, v15, s[sgprSrdScaleAlphaVec:sgprSrdScaleAlphaVec+3], 0 offen offset:0 // Load ScaleAlphaVec
v_lshlrev_b32 v16, 0x2, v[vgprSerial]              // Local address scaled by BPE
s_barrier                                          // wait for all global loads.
s_waitcnt vmcnt(1)                                 // wait for global load
v_cvt_f32_bf16 v12, v12 src0_sel:WORD_0            // cvt bf16 to fp32. 
ds_write_b32 v16, v12 offset:0                     // store bias
v_cmp_gt_u32 s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1], s[sgprSrdScaleAlphaVec+2], 0 //  == 0 ?
s_waitcnt vmcnt(0)                                 // wait for global load
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_cndmask_b32 v13, 1.0, v13, s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1] // 1. mul 1 if 0
ds_write_b32 v16, v13 offset:512                   // store scaleAlpha
s_branch label_Load_Bias_End                       // Branch to load bias end
label_Load_Bias_End:
.set sgprAddressScaleA, UNDEF
.set sgprAddressScaleB, UNDEF
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprSrdScaleAlphaVec, UNDEF
v_mov_b32 v12, s[sgprAlpha]
s_waitcnt lgkmcnt(0)                               // wait for scaleAB load
v_mul_f32 v12, v12, s8
v_mul_f32 v12, v12, s9
s_nop 0                                            // 1 wait states
s_mov_b32 s15, s[sgprAlpha]                        // Save alpha value
v_readfirstlane_b32 s[sgprAlpha], v12              // Update Alpha

/* hoisted 16bit dwordx4 store lane math (wave-invariant, once per store) */
v_and_b32 v21, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v21, 4, v21                          // lane_group = lane_id >> 4
v_lshlrev_b32 v21, 3, v21                          // vgprLaneGroupDelta = lane_group * 8
v_lshrrev_b32 v20, 3, v21                          // lane_group = vgprLaneGroupDelta >> 3
v_and_b32 v20, 1, v20                              // lane_group & 1
v_mul_lo_u32 v20, v20, 24                          // (lane_group&1)*12 rows = permlane16 row-byte delta
s_cmp_eq_u32 s[sgprStreamKLocalStart], 0           // does wg start tile?
s_cbranch_scc1 label_NoBranch_33                   // Only branch on scc0
s_getpc_b64 s[72:73]                               // addr of next instr
s_add_i32 s74, label_SK_Partials_4, 4              // target branch offset
s_add_u32 s72, s72, s74                            // add target branch offset
s_addc_u32 s73, s73, 0                             // add high and carry
s_setpc_b64 s[72:73]                               // branch to label_SK_Partials_4
label_NoBranch_33:
v_readfirstlane_b32 s8, v1
s_cmp_eq_u32 s[sgprStreamKLocalEnd], s8            // does wg finish tile?
s_cbranch_scc1 label_SK_Store                      // Branch if started and finished tile, go to regular store code
v_readfirstlane_b32 s38, v7
s_add_u32 s9, s38, 1                               // input partial tile index
v_readfirstlane_b32 s39, v2
v_readfirstlane_b32 s72, v3
s_mul_hi_u32 s65, s[sgprPersistentIterationEnd], s39 // s_magic mul, div alg 2
s_lshr_b32 s66, s72, 31                            // tmpS = extract abit
s_mul_i32 s64, s[sgprPersistentIterationEnd], s66  // s_magic mul, div alg 2
s_add_u32 s64, s64, s65
s_and_b32 s66, s72, 2147483647                     // tmpS = remove abit to final shift
s_lshr_b32 s64, s64, s66                           // sMagicDiv Alg 2
s_mul_i32 s64, s64, s8                             // start iteration of partial tile
s_sub_u32 s38, s[sgprPersistentIterationEnd], s64  // calc iterations completed by this WG
label_SK_Fixup:
s_lshl_b32 s64, s9, 2                              // flag offset based on physical partial slot
s_waitcnt vmcnt(0)                                 // acquire: drain before reading partials
v_mov_b32 v23, 0                                   // zero vaddr offset
s_mov_b64 s[72:73], s[sgprAddressFlags:sgprAddressFlags+1]
s_mov_b32 s74, BufferOOB
s_mov_b32 s75, Srd127_96
buffer_load_dword v15, v23, s[72:75], s64 offen offset:0 sc0 sc1 // acquire: get flag (VMEM)
s_waitcnt vmcnt(0)                                 // acquire: wait VMEM flag load
v_readfirstlane_b32 s66, v15                       // move VMEM flag to SGPR for compare
s_cmp_eq_u32 s66, 1                                // check if ready
s_cbranch_scc0 label_SK_Fixup                      // if flag not set, wait and check again
s_waitcnt vmcnt(0)                                 // acquire: drain before reading partials
s_barrier                                          // wait for all workgroups before resetting flag
v_readfirstlane_b32 s66, v[vgprSerial]             // Wave 0 updates flags
s_cmp_eq_u32 s66, 0                                // Check for wave 0
s_cbranch_scc0 label_SK_SkipFlagReset              // Skip flag reset
v_mov_b32 v15, s66                                 // move flag value to vgpr
v_mov_b32 v23, 0                                   // zero vaddr offset
s_mov_b64 s[72:73], s[sgprAddressFlags:sgprAddressFlags+1]
s_mov_b32 s74, BufferOOB
s_mov_b32 s75, Srd127_96
s_sub_u32 s76, 0, exec_lo
s_subb_u32 s77, 0, exec_hi
s_and_saveexec_b64 s[76:77], s[76:77]
buffer_store_dword v15, v23, s[72:75], s64 offen offset:0 sc0 sc1 // reset flag
s_waitcnt vmcnt(0)                                 // release: wait for partials stores before flag
s_mov_b64 exec, s[76:77]
label_SK_SkipFlagReset:
label_Fixup_E0:
// jump to deferred fixup block
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_Fixup_E0_Deferred, 4          // target branch offset
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_Fixup_E0_Deferred
/* ============================================================ */
/*  Fixup block deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_Fixup_E0_Deferred_Return:
v_readfirstlane_b32 s8, v6
v_readfirstlane_b32 s64, v1
s_mul_i32 s8, s8, s64
v_readfirstlane_b32 s39, v4
v_readfirstlane_b32 s64, v5
s_mul_i32 s39, s39, s64
s_sub_u32 s8, s8, s39                              // skTiles * ItersPerTile - SKItersPerWG * skGrid
v_readfirstlane_b32 s64, v3                        // USO: read MagicShiftItersPerTile from VGPR cache
s_bitcmp1_b32 s64, 29                              // USO on? (bit 29 of MagicShiftItersPerTile); off -> historical global peer size
s_cbranch_scc0 label_SK_PeerGlobal                 // USO off -> historical global mapping
v_readfirstlane_b32 s64, v6
v_readfirstlane_b32 s65, v5
s_cmp_eq_u32 s64, 0                                // skTiles == 0?
s_cbranch_scc1 label_SK_PeerNoTiles                // global peer size
v_cvt_f32_u32 v23, s64                             // skGrid % skTiles
v_rcp_iflag_f32 v23, v23                           // skGrid % skTiles
v_mov_b32 v24, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v23, v24, v23                            // 2^32 / divisor
v_cvt_u32_f32 v23, v23                             // skGrid % skTiles
v_mul_lo_u32 v24, v23, s64                         // refine 2^32 / divisor
v_sub_u32 v24, 0, v24                              // refine 2^32 / divisor
v_mul_hi_u32 v24, v23, v24                         // refine 2^32 / divisor
v_add_u32 v23, v23, v24                            // refine 2^32 / divisor
v_mul_hi_u32 v23, s65, v23                         // skGrid % skTiles
v_mul_lo_u32 v24, v23, s64                         // skGrid % skTiles
v_sub_u32 v24, s65, v24                            // skGrid % skTiles
v_cmpx_ge_u32 exec, v24, s64                       // remainder >= divisor?
v_add_u32 v23, 1, v23                              // quotient + 1
v_sub_u32 v24, v24, s64                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v24, s64                       // remainder >= divisor?
v_add_u32 v23, 1, v23                              // quotient + 1
v_sub_u32 v24, v24, s64                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s39, v23                       // quotient
v_readfirstlane_b32 s39, v24                       // remainder
s_cmp_eq_u32 s39, 0                                // skGrid % skTiles == 0?
s_cbranch_scc0 label_SK_PeerGlobal                 // ragged -> global peer
label_SK_PeerPerTile:
v_readfirstlane_b32 s64, v6
v_readfirstlane_b32 s65, v5
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_cvt_f32_u32 v23, s64                             // F = skGrid / skTiles
v_rcp_iflag_f32 v23, v23                           // F = skGrid / skTiles
v_mov_b32 v24, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v23, v24, v23                            // 2^32 / divisor
v_cvt_u32_f32 v23, v23                             // F = skGrid / skTiles
v_mul_lo_u32 v24, v23, s64                         // refine 2^32 / divisor
v_sub_u32 v24, 0, v24                              // refine 2^32 / divisor
v_mul_hi_u32 v24, v23, v24                         // refine 2^32 / divisor
v_add_u32 v23, v23, v24                            // refine 2^32 / divisor
v_mul_hi_u32 v23, s65, v23                         // F = skGrid / skTiles
v_mul_lo_u32 v24, v23, s64                         // F = skGrid / skTiles
v_sub_u32 v24, s65, v24                            // F = skGrid / skTiles
v_cmpx_ge_u32 exec, v24, s64                       // remainder >= divisor?
v_add_u32 v23, 1, v23                              // quotient + 1
v_sub_u32 v24, v24, s64                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v24, s64                       // remainder >= divisor?
v_add_u32 v23, 1, v23                              // quotient + 1
v_sub_u32 v24, v24, s64                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s39, v23                       // quotient
s_mov_b32 s8, s39                                  // F = skGrid / skTiles
v_readfirstlane_b32 s64, v4
v_cvt_f32_u32 v23, s8                              // s = cta % F
v_rcp_iflag_f32 v23, v23                           // s = cta % F
v_mov_b32 v24, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v23, v24, v23                            // 2^32 / divisor
v_cvt_u32_f32 v23, v23                             // s = cta % F
v_mul_lo_u32 v24, v23, s8                          // refine 2^32 / divisor
v_sub_u32 v24, 0, v24                              // refine 2^32 / divisor
v_mul_hi_u32 v24, v23, v24                         // refine 2^32 / divisor
v_add_u32 v23, v23, v24                            // refine 2^32 / divisor
v_mul_hi_u32 v23, s9, v23                          // s = cta % F
v_mul_lo_u32 v24, v23, s8                          // s = cta % F
v_sub_u32 v24, s9, v24                             // s = cta % F
v_cmpx_ge_u32 exec, v24, s8                        // remainder >= divisor?
v_add_u32 v23, 1, v23                              // quotient + 1
v_sub_u32 v24, v24, s8                             // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v24, s8                        // remainder >= divisor?
v_add_u32 v23, 1, v23                              // quotient + 1
v_sub_u32 v24, v24, s8                             // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0                                            // gfx950 pilot dependency issue spacing
v_readfirstlane_b32 s39, v23                       // quotient
v_readfirstlane_b32 s39, v24                       // remainder
v_readfirstlane_b32 s65, v1
s_mul_i32 s8, s8, s64                              // F * SKItersPerWG
s_sub_u32 s8, s65, s8                              // remI = ItersPerTile - F*W
s_cmp_lt_u32 s39, s8                               // s < remI?
s_cselect_b32 s39, 1, 0                            // extra iter within tile
s_add_u32 s39, s64, s39                            // chunk = W + (s < remI)
s_branch label_SK_PeerDone                         // skip global peer
label_SK_PeerNoTiles:
label_SK_PeerGlobal:
v_readfirstlane_b32 s64, v4
s_add_u32 s39, s64, 1                              // Add extra iter
s_cmp_lt_u32 s9, s8                                // Check if next WG had an extra iteration
s_cselect_b32 s39, s39, s64                        // Select correct number of iterations for next WG
label_SK_PeerDone:
s_add_u32 s38, s38, s39                            // next partial tile iteration
s_add_u32 s9, s9, 1                                // next partial tile index
v_readfirstlane_b32 s8, v1
s_cmp_lt_u32 s38, s8                               // done loading partial tiles?
s_cbranch_scc1 label_SK_Fixup                      // Branch to continue fixup loop
label_SK_Store:
s_cmpk_eq_u32 s[sgprBeta], 0                       // Beta == 0
s_cbranch_scc0 label_GW_B1_GSU1                    // Branch if Beta is not zero

label_GW_B0_GSU1_3:
label_GW_B0_FD0_GSU1_3:

/* Edge/NonEdge store path check (M): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s64, 31, s[sgprSizeI]                    // s64 = s[sgprSizeI] % 32
s_add_u32 s65, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s65                // wg0 >= nwg0-1 ?
s_cselect_b32 s64, s64, 0                          // myRem = last WG ? rem : 0
s_and_b32 s64, s64, 7                              // myRem % 8 (subtile alignment check)
s_cmpk_gt_u32 s64, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B0_FD0_VW4_GSU1_Else_3     // jump to edge if not subtile-aligned

/* Edge/NonEdge store path check (N (isSize1)): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s64, 63, s[sgprSizeJ]                    // s64 = s[sgprSizeJ] % 64
s_add_u32 s65, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s65                // wg1 >= nwg1-1 ?
s_cselect_b32 s64, s64, 0                          // myRem = last WG ? rem : 0
s_and_b32 s64, s64, 0                              // myRem % 1 (subtile alignment check)
s_cmpk_gt_u32 s64, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B0_FD0_VW4_GSU1_Then_3     // jump to edge if not subtile-aligned
label_GW_B0_FD0_VW4_GSU1_NonEdge_3:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=4 */

/* UseSubtileImpl NonEdge guards: numValidD1Steps (MatrixInstM=16) and numValid16NBlocks */
v_readfirstlane_b32 s8, v[vgprSerial]              // lane 0 serial of this wave
s_lshr_b32 s8, s8, 6                               // waveId = serial >> 6
s_and_b32 s8, s8, 1                                // waveIdM = waveId & (numWavesM-1=1)
/* M-guard: numValidD1Steps = min(ceil(max(validM-waveBase,0)/16), MIWaveTile[0]=1) */
s_mul_i32 s[sgprSubtileMGuard], s[sgprWorkGroup0], 32 // WG0 * MT0
s_mul_i32 s8, s8, 16                               // waveBase = waveIdM * waveGroupM(16)
s_add_u32 s8, s8, s[sgprSubtileMGuard]             // totalMOffset = waveBase + WG0*MT0
s_sub_u32 s[sgprSubtileMGuard], s[sgprSizeI], s8   // validM_wave = SizeI - totalMOffset; SCC=1 if OOB
s_cselect_b32 s[sgprSubtileMGuard], 0, s[sgprSubtileMGuard] // remainder = 0 if OOB
s_min_u32 s8, s[sgprSubtileMGuard], 16             // validM_wave = min(remainder, waveGroupM=16) (precomputed for exec mask)
s_add_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 15 // ceil: remainder + (16-1)
s_lshr_b32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 4 // numValidD1Steps = ceil(remainder / 16)
s_min_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 1 // clamp to MIWaveTile[0]=1
/* N-guard: numValid16NBlocks = min(max(validN-waveBaseN,0), waveSpanN=64) >> 4 */
s_mul_i32 s[sgprSubtileNGuard], s[sgprWorkGroup1], 64 // WG1 * MT1
s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], s[sgprSubtileNGuard] // validN = SizeJ - WG1*MT1
s_sub_u32 s9, s[sgprSubtileNGuard], 64             // validN_wave - waveSpanN; SCC=1 if validN_wave < waveSpanN
s_cselect_b32 s[sgprSubtileNGuard], s[sgprSubtileNGuard], 64 // min(validN_wave, waveSpanN)
/* SubtileStoreAlign8: SubtileNGuard stores clamped (not >>4) for arbitrary N mask */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4); (2,0,0,0:vw4); (3,0,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s64, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v8, s64
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[60:63], v24 offset:0                // load Bias
ds_read_b128 v[64:67], v24 offset:512              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_lshl_u32 v15, v11, v8, 1                     // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=8, coord0Vgpr=8 (multiple bpe)

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0), (3, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+16], s[sgprAlpha], v[vgprValuC+0] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+17], s[sgprAlpha], v[vgprValuC+1] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+18], s[sgprAlpha], v[vgprValuC+2] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+3] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+20], s[sgprAlpha], v[vgprValuC+4] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+21], s[sgprAlpha], v[vgprValuC+5] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+22], s[sgprAlpha], v[vgprValuC+6] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+23], s[sgprAlpha], v[vgprValuC+7] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+24], s[sgprAlpha], v[vgprValuC+8] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+25], s[sgprAlpha], v[vgprValuC+9] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+26], s[sgprAlpha], v[vgprValuC+10] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+27], s[sgprAlpha], v[vgprValuC+11] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+28], s[sgprAlpha], v[vgprValuC+12] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+29], s[sgprAlpha], v[vgprValuC+13] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+30], s[sgprAlpha], v[vgprValuC+14] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+31], s[sgprAlpha], v[vgprValuC+15] // Multiply MI out reg with alpha

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16

/* permlane16 row-byte delta already hoisted out of the batch preamble */

/* 16bit dwordx4: lane_group*8 already hoisted out of the batch preamble */

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[64:65], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[66:67], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[60:61], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[62:63], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[64:65], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[66:67], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[60:61], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[62:63], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[64:65], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[66:67], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[60:61], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[62:63], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], v[64:65], v[vgprValuC+28:vgprValuC+28+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], v[66:67], v[vgprValuC+30:vgprValuC+30+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_pk_add_f32 v[vgprValuC+28:vgprValuC+28+1], v[60:61], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[vgprValuC+30:vgprValuC+30+1], v[62:63], v[vgprValuC+30:vgprValuC+30+1] // C += bias
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_4  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v18, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v19, v18, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v18, 1, v19                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v18, v18, v21                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s64, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v18, v18, s64                            // vaddr += wg0_M_off
v_lshrrev_b32 v19, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v19, 1, v19                              // waveId0 = waveId & 1
s_mov_b32 s64, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v19, v19, s64                         // wave_M_off = waveId0 * 32
v_add_u32 v18, v18, v19                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v16, v[vgprValuC+16], v[vgprValuC+17] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v17, v[vgprValuC+18], v[vgprValuC+19] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[64:65], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_4               // interior M block -> mask stays -1
s_lshl_b32 s66, s8, 2                              // validM_wave * 4
s_sub_u32 s66, 64, s66                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[64:65], -1, s66                       // M mask = -1 >> shiftAmt
label_align8_m_done_4:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_4               // interior N block -> mask unchanged
s_and_b32 s66, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_4               // partialN==0 -> full 16-col block
s_lshl_b32 s66, 1, s66                             // 1 << partialN
s_sub_u32 s66, s66, 1                              // (1 << partialN) - 1
s_lshl_b32 s67, s66, 16                            // replicate to hi16
s_or_b32 s66, s66, s67                             // N mask word = lo16 | hi16
s_and_b32 s64, s64, s66                            // mask_lo &= N mask
s_and_b32 s65, s65, s66                            // mask_hi &= N mask
label_align8_n_full_4:
label_align8_n_done_4:
s_mov_b64 exec, s[64:65]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[16:17], v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_4:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s64, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_4  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v18, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v19, v18, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v18, 1, v19                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v18, v18, v21                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s64, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v18, v18, s64                            // vaddr += wg0_M_off
v_lshrrev_b32 v19, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v19, 1, v19                              // waveId0 = waveId & 1
s_mov_b32 s64, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v19, v19, s64                         // wave_M_off = waveId0 * 32
v_add_u32 v18, v18, v19                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v16, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v17, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[64:65], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_5               // interior M block -> mask stays -1
s_lshl_b32 s66, s8, 2                              // validM_wave * 4
s_sub_u32 s66, 64, s66                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[64:65], -1, s66                       // M mask = -1 >> shiftAmt
label_align8_m_done_5:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_5               // interior N block -> mask unchanged
s_and_b32 s66, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_5               // partialN==0 -> full 16-col block
s_lshl_b32 s66, 1, s66                             // 1 << partialN
s_sub_u32 s66, s66, 1                              // (1 << partialN) - 1
s_lshl_b32 s67, s66, 16                            // replicate to hi16
s_or_b32 s66, s66, s67                             // N mask word = lo16 | hi16
s_and_b32 s64, s64, s66                            // mask_lo &= N mask
s_and_b32 s65, s65, s66                            // mask_hi &= N mask
label_align8_n_full_5:
label_align8_n_done_5:
s_mov_b64 exec, s[64:65]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[16:17], v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_4:  /// end of N group blockIdxN=1 (M cbranch target)
s_mul_i32 s64, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // quick-exit: clamped > 32? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=2, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N2_end_4  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v18, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v19, v18, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v18, 1, v19                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v18, v18, v21                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s64, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v18, v18, s64                            // vaddr += wg0_M_off
v_lshrrev_b32 v19, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v19, 1, v19                              // waveId0 = waveId & 1
s_mov_b32 s64, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v19, v19, s64                         // wave_M_off = waveId0 * 32
v_add_u32 v18, v18, v19                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v16, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v17, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[64:65], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_6               // interior M block -> mask stays -1
s_lshl_b32 s66, s8, 2                              // validM_wave * 4
s_sub_u32 s66, 64, s66                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[64:65], -1, s66                       // M mask = -1 >> shiftAmt
label_align8_m_done_6:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // clamped > 48? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_6               // interior N block -> mask unchanged
s_and_b32 s66, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_6               // partialN==0 -> full 16-col block
s_lshl_b32 s66, 1, s66                             // 1 << partialN
s_sub_u32 s66, s66, 1                              // (1 << partialN) - 1
s_lshl_b32 s67, s66, 16                            // replicate to hi16
s_or_b32 s66, s66, s67                             // N mask word = lo16 | hi16
s_and_b32 s64, s64, s66                            // mask_lo &= N mask
s_and_b32 s65, s65, s66                            // mask_hi &= N mask
label_align8_n_full_6:
label_align8_n_done_6:
s_mov_b64 exec, s[64:65]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[16:17], v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N2_end_4:  /// end of N group blockIdxN=2 (M cbranch target)
s_mul_i32 s64, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // quick-exit: clamped > 48? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=3, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N3_end_4  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v18, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v19, v18, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v18, 1, v19                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v18, v18, v21                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s64, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v18, v18, s64                            // vaddr += wg0_M_off
v_lshrrev_b32 v19, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v19, 1, v19                              // waveId0 = waveId & 1
s_mov_b32 s64, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v19, v19, s64                         // wave_M_off = waveId0 * 32
v_add_u32 v18, v18, v19                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v16, v[vgprValuC+28], v[vgprValuC+29] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v17, v[vgprValuC+30], v[vgprValuC+31] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[64:65], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_7               // interior M block -> mask stays -1
s_lshl_b32 s66, s8, 2                              // validM_wave * 4
s_sub_u32 s66, 64, s66                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[64:65], -1, s66                       // M mask = -1 >> shiftAmt
label_align8_m_done_7:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 64             // clamped > 64? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_7               // interior N block -> mask unchanged
s_and_b32 s66, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_7               // partialN==0 -> full 16-col block
s_lshl_b32 s66, 1, s66                             // 1 << partialN
s_sub_u32 s66, s66, 1                              // (1 << partialN) - 1
s_lshl_b32 s67, s66, 16                            // replicate to hi16
s_or_b32 s66, s66, s67                             // N mask word = lo16 | hi16
s_and_b32 s64, s64, s66                            // mask_lo &= N mask
s_and_b32 s65, s65, s66                            // mask_hi &= N mask
label_align8_n_full_7:
label_align8_n_done_7:
s_mov_b64 exec, s[64:65]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[16:17], v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N3_end_4:  /// end of N group blockIdxN=3 (M cbranch target)
label_subtile_all_stores_end_4:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End_4                            // jump to end
label_GW_B0_FD0_VW4_GSU1_NonEdgeEnd_3:
label_GW_B0_FD0_VW4_GSU1_Then_3:
// edge store (deferred)
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW4_Then_Deferred_4, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_5             // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_4
label_ThenDeferredDir_5:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_4
/* ============================================================ */
/*  Edge store B0 FD0 VW4 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW4_Then_Deferred_Return_4:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s38, label_GW_End_4, 4                   // target branch offset
s_cmp_ge_i32 s38, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_5       // jump when positive
s_abs_i32 s38, s38                                 // abs offset
s_sub_u32 s8, s8, s38                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_4
label_ThenDeferredReturnDir_5:
s_add_u32 s8, s8, s38                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_4
label_GW_B0_FD0_VW4_GSU1_Else_3:
label_GW_B0_FD0_VW1_GSU1_Else:
label_GW_B0_FD0_VW1_GSU1_Then:
// edge store (deferred)
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW1_Then_Deferred_1, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_4             // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_1
label_ThenDeferredDir_4:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_1
/* ============================================================ */
/*  Edge store B0 FD0 VW1 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW1_Then_Deferred_Return_1:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s38, label_GW_End_4, 4                   // target branch offset
s_cmp_ge_i32 s38, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_4       // jump when positive
s_abs_i32 s38, s38                                 // abs offset
s_sub_u32 s8, s8, s38                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_4
label_ThenDeferredReturnDir_4:
s_add_u32 s8, s8, s38                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_4
label_GW_B1_GSU1:
label_GW_B1_FD0_GSU1:

/* Edge/NonEdge store path check (M): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s64, 31, s[sgprSizeI]                    // s64 = s[sgprSizeI] % 32
s_add_u32 s65, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s65                // wg0 >= nwg0-1 ?
s_cselect_b32 s64, s64, 0                          // myRem = last WG ? rem : 0
s_and_b32 s64, s64, 7                              // myRem % 8 (subtile alignment check)
s_cmpk_gt_u32 s64, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B1_FD0_VW4_GSU1_Else       // jump to edge if not subtile-aligned

/* Edge/NonEdge store path check (N (isSize1)): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s64, 63, s[sgprSizeJ]                    // s64 = s[sgprSizeJ] % 64
s_add_u32 s65, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s65                // wg1 >= nwg1-1 ?
s_cselect_b32 s64, s64, 0                          // myRem = last WG ? rem : 0
s_and_b32 s64, s64, 0                              // myRem % 1 (subtile alignment check)
s_cmpk_gt_u32 s64, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B1_FD0_VW4_GSU1_Then       // jump to edge if not subtile-aligned
label_GW_B1_FD0_VW4_GSU1_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=4 */

/* UseSubtileImpl NonEdge guards: numValidD1Steps (MatrixInstM=16) and numValid16NBlocks */
v_readfirstlane_b32 s8, v[vgprSerial]              // lane 0 serial of this wave
s_lshr_b32 s8, s8, 6                               // waveId = serial >> 6
s_and_b32 s8, s8, 1                                // waveIdM = waveId & (numWavesM-1=1)
/* M-guard: numValidD1Steps = min(ceil(max(validM-waveBase,0)/16), MIWaveTile[0]=1) */
s_mul_i32 s[sgprSubtileMGuard], s[sgprWorkGroup0], 32 // WG0 * MT0
s_mul_i32 s8, s8, 16                               // waveBase = waveIdM * waveGroupM(16)
s_add_u32 s8, s8, s[sgprSubtileMGuard]             // totalMOffset = waveBase + WG0*MT0
s_sub_u32 s[sgprSubtileMGuard], s[sgprSizeI], s8   // validM_wave = SizeI - totalMOffset; SCC=1 if OOB
s_cselect_b32 s[sgprSubtileMGuard], 0, s[sgprSubtileMGuard] // remainder = 0 if OOB
s_min_u32 s8, s[sgprSubtileMGuard], 16             // validM_wave = min(remainder, waveGroupM=16) (precomputed for exec mask)
s_add_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 15 // ceil: remainder + (16-1)
s_lshr_b32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 4 // numValidD1Steps = ceil(remainder / 16)
s_min_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 1 // clamp to MIWaveTile[0]=1
/* N-guard: numValid16NBlocks = min(max(validN-waveBaseN,0), waveSpanN=64) >> 4 */
s_mul_i32 s[sgprSubtileNGuard], s[sgprWorkGroup1], 64 // WG1 * MT1
s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], s[sgprSubtileNGuard] // validN = SizeJ - WG1*MT1
s_sub_u32 s9, s[sgprSubtileNGuard], 64             // validN_wave - waveSpanN; SCC=1 if validN_wave < waveSpanN
s_cselect_b32 s[sgprSubtileNGuard], s[sgprSubtileNGuard], 64 // min(validN_wave, waveSpanN)
/* SubtileStoreAlign8: SubtileNGuard stores clamped (not >>4) for arbitrary N mask */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4); (2,0,0,0:vw4); (3,0,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v23, v10, v8, 1                     // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=8, coord0Vgpr=8 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[26:27], v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s64, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v8, s64
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[60:63], v24 offset:0                // load Bias
ds_read_b128 v[64:67], v24 offset:512              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // subtile C load: clamped > 16?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s64, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[68:69], v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // subtile C load: clamped > 32?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s64, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[70:71], v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // subtile C load: clamped > 48?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s64, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[72:73], v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
v_add_lshl_u32 v15, v11, v8, 1                     // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=8, coord0Vgpr=8 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0), (3, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+16], s[sgprAlpha], v[vgprValuC+0] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+17], s[sgprAlpha], v[vgprValuC+1] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+18], s[sgprAlpha], v[vgprValuC+2] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+3] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+20], s[sgprAlpha], v[vgprValuC+4] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+21], s[sgprAlpha], v[vgprValuC+5] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+22], s[sgprAlpha], v[vgprValuC+6] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+23], s[sgprAlpha], v[vgprValuC+7] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+24], s[sgprAlpha], v[vgprValuC+8] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+25], s[sgprAlpha], v[vgprValuC+9] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+26], s[sgprAlpha], v[vgprValuC+10] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+27], s[sgprAlpha], v[vgprValuC+11] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+28], s[sgprAlpha], v[vgprValuC+12] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+29], s[sgprAlpha], v[vgprValuC+13] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+30], s[sgprAlpha], v[vgprValuC+14] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+31], s[sgprAlpha], v[vgprValuC+15] // Multiply MI out reg with alpha

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16

/* permlane16 row-byte delta already hoisted out of the batch preamble */

/* 16bit dwordx4: lane_group*8 already hoisted out of the batch preamble */

s_waitcnt lgkmcnt(0), vmcnt(3)                     // vlcnt(3) = 4 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[64:65], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[66:67], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_cvt_f32_bf16 v12, v26 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v26 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v27 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v27 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[60:61], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[62:63], v[vgprValuC+18:vgprValuC+18+1] // C += bias

s_waitcnt vmcnt(2)                                 // vlcnt(2) = 4 - 2 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[64:65], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[66:67], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_cvt_f32_bf16 v12, v68 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v68 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v69 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v69 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[60:61], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[62:63], v[vgprValuC+22:vgprValuC+22+1] // C += bias

s_waitcnt vmcnt(1)                                 // vlcnt(1) = 4 - 3 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[64:65], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[66:67], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_cvt_f32_bf16 v12, v70 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v70 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v71 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v71 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[60:61], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[62:63], v[vgprValuC+26:vgprValuC+26+1] // C += bias

s_waitcnt vmcnt(0)                                 // vlcnt(0) = 4 - 4 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], v[64:65], v[vgprValuC+28:vgprValuC+28+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], v[66:67], v[vgprValuC+30:vgprValuC+30+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_cvt_f32_bf16 v12, v72 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+28], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v72 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+29], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v73 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+30], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v73 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+31], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+28:vgprValuC+28+1], v[60:61], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[vgprValuC+30:vgprValuC+30+1], v[62:63], v[vgprValuC+30:vgprValuC+30+1] // C += bias
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_3      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_3  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v18, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v19, v18, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v18, 1, v19                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v18, v18, v21                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s64, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v18, v18, s64                            // vaddr += wg0_M_off
v_lshrrev_b32 v19, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v19, 1, v19                              // waveId0 = waveId & 1
s_mov_b32 s64, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v19, v19, s64                         // wave_M_off = waveId0 * 32
v_add_u32 v18, v18, v19                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v16, v[vgprValuC+16], v[vgprValuC+17] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v17, v[vgprValuC+18], v[vgprValuC+19] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[64:65], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done                 // interior M block -> mask stays -1
s_lshl_b32 s66, s8, 2                              // validM_wave * 4
s_sub_u32 s66, 64, s66                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[64:65], -1, s66                       // M mask = -1 >> shiftAmt
label_align8_m_done:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done                 // interior N block -> mask unchanged
s_and_b32 s66, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full                 // partialN==0 -> full 16-col block
s_lshl_b32 s66, 1, s66                             // 1 << partialN
s_sub_u32 s66, s66, 1                              // (1 << partialN) - 1
s_lshl_b32 s67, s66, 16                            // replicate to hi16
s_or_b32 s66, s66, s67                             // N mask word = lo16 | hi16
s_and_b32 s64, s64, s66                            // mask_lo &= N mask
s_and_b32 s65, s65, s66                            // mask_hi &= N mask
label_align8_n_full:
label_align8_n_done:
s_mov_b64 exec, s[64:65]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[16:17], v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_3:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s64, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_3      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_3  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v18, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v19, v18, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v18, 1, v19                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v18, v18, v21                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s64, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v18, v18, s64                            // vaddr += wg0_M_off
v_lshrrev_b32 v19, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v19, 1, v19                              // waveId0 = waveId & 1
s_mov_b32 s64, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v19, v19, s64                         // wave_M_off = waveId0 * 32
v_add_u32 v18, v18, v19                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v16, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v17, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[64:65], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_1               // interior M block -> mask stays -1
s_lshl_b32 s66, s8, 2                              // validM_wave * 4
s_sub_u32 s66, 64, s66                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[64:65], -1, s66                       // M mask = -1 >> shiftAmt
label_align8_m_done_1:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_1               // interior N block -> mask unchanged
s_and_b32 s66, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_1               // partialN==0 -> full 16-col block
s_lshl_b32 s66, 1, s66                             // 1 << partialN
s_sub_u32 s66, s66, 1                              // (1 << partialN) - 1
s_lshl_b32 s67, s66, 16                            // replicate to hi16
s_or_b32 s66, s66, s67                             // N mask word = lo16 | hi16
s_and_b32 s64, s64, s66                            // mask_lo &= N mask
s_and_b32 s65, s65, s66                            // mask_hi &= N mask
label_align8_n_full_1:
label_align8_n_done_1:
s_mov_b64 exec, s[64:65]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[16:17], v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_3:  /// end of N group blockIdxN=1 (M cbranch target)
s_mul_i32 s64, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // quick-exit: clamped > 32? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_3      // quick-exit: N OOB at blockIdxN=2, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N2_end_3  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v18, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v19, v18, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v18, 1, v19                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v18, v18, v21                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s64, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v18, v18, s64                            // vaddr += wg0_M_off
v_lshrrev_b32 v19, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v19, 1, v19                              // waveId0 = waveId & 1
s_mov_b32 s64, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v19, v19, s64                         // wave_M_off = waveId0 * 32
v_add_u32 v18, v18, v19                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v16, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v17, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[64:65], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_2               // interior M block -> mask stays -1
s_lshl_b32 s66, s8, 2                              // validM_wave * 4
s_sub_u32 s66, 64, s66                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[64:65], -1, s66                       // M mask = -1 >> shiftAmt
label_align8_m_done_2:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // clamped > 48? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_2               // interior N block -> mask unchanged
s_and_b32 s66, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_2               // partialN==0 -> full 16-col block
s_lshl_b32 s66, 1, s66                             // 1 << partialN
s_sub_u32 s66, s66, 1                              // (1 << partialN) - 1
s_lshl_b32 s67, s66, 16                            // replicate to hi16
s_or_b32 s66, s66, s67                             // N mask word = lo16 | hi16
s_and_b32 s64, s64, s66                            // mask_lo &= N mask
s_and_b32 s65, s65, s66                            // mask_hi &= N mask
label_align8_n_full_2:
label_align8_n_done_2:
s_mov_b64 exec, s[64:65]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[16:17], v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N2_end_3:  /// end of N group blockIdxN=2 (M cbranch target)
s_mul_i32 s64, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // quick-exit: clamped > 48? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_3      // quick-exit: N OOB at blockIdxN=3, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N3_end_3  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v18, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v19, v18, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v18, 1, v19                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v18, v18, v21                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s64, s[sgprWorkGroup0], 64               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v18, v18, s64                            // vaddr += wg0_M_off
v_lshrrev_b32 v19, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v19, 1, v19                              // waveId0 = waveId & 1
s_mov_b32 s64, 32                                  // waveM_stride_bpe=32
v_mul_lo_u32 v19, v19, s64                         // wave_M_off = waveId0 * 32
v_add_u32 v18, v18, v19                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v16, v[vgprValuC+28], v[vgprValuC+29] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v17, v[vgprValuC+30], v[vgprValuC+31] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[64:65], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_3               // interior M block -> mask stays -1
s_lshl_b32 s66, s8, 2                              // validM_wave * 4
s_sub_u32 s66, 64, s66                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[64:65], -1, s66                       // M mask = -1 >> shiftAmt
label_align8_m_done_3:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 64             // clamped > 64? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_3               // interior N block -> mask unchanged
s_and_b32 s66, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_3               // partialN==0 -> full 16-col block
s_lshl_b32 s66, 1, s66                             // 1 << partialN
s_sub_u32 s66, s66, 1                              // (1 << partialN) - 1
s_lshl_b32 s67, s66, 16                            // replicate to hi16
s_or_b32 s66, s66, s67                             // N mask word = lo16 | hi16
s_and_b32 s64, s64, s66                            // mask_lo &= N mask
s_and_b32 s65, s65, s66                            // mask_hi &= N mask
label_align8_n_full_3:
label_align8_n_done_3:
s_mov_b64 exec, s[64:65]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[16:17], v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N3_end_3:  /// end of N group blockIdxN=3 (M cbranch target)
label_subtile_all_stores_end_3:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End_4                            // jump to end
label_GW_B1_FD0_VW4_GSU1_NonEdgeEnd:
label_GW_B1_FD0_VW4_GSU1_Then:
// edge store (deferred)
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B1_FD0_VW4_Then_Deferred, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_3             // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred
label_ThenDeferredDir_3:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred
/* ============================================================ */
/*  Edge store B1 FD0 VW4 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B1_FD0_VW4_Then_Deferred_Return:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s38, label_GW_End_4, 4                   // target branch offset
s_cmp_ge_i32 s38, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_3       // jump when positive
s_abs_i32 s38, s38                                 // abs offset
s_sub_u32 s8, s8, s38                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_4
label_ThenDeferredReturnDir_3:
s_add_u32 s8, s8, s38                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_4
label_GW_B1_FD0_VW4_GSU1_Else:
label_GW_B1_FD0_VW1_GSU1_Else:
label_GW_B1_FD0_VW1_GSU1_Then:
// edge store (deferred)
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B1_FD0_VW1_Then_Deferred, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_2             // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred
label_ThenDeferredDir_2:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred
/* ============================================================ */
/*  Edge store B1 FD0 VW1 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B1_FD0_VW1_Then_Deferred_Return:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s38, label_GW_End_4, 4                   // target branch offset
s_cmp_ge_i32 s38, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_2       // jump when positive
s_abs_i32 s38, s38                                 // abs offset
s_sub_u32 s8, s8, s38                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_4
label_ThenDeferredReturnDir_2:
s_add_u32 s8, s8, s38                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_4
label_SK_Partials_4:
label_GW_Partials_E0:
// writePartials (deferred)
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_Partials_E0_Deferred, 4    // target branch offset
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_Partials_E0_Deferred
/* ============================================================ */
/*  WritePartials block deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_Partials_E0_Deferred_Return:
s_branch label_GW_End_4                            // jump to end
label_GW_End_4:
s_mov_b32 s[sgprAlpha], s15                        // Restore alpha value
label_SkipPostLoopStore:
label_PersistentLoopClose:
s_cmp_ge_u32 s[sgprPersistentIteration], s[sgprPersistentIterationEnd] // Check whether assigned work is exhausted
s_cbranch_scc1 label_StaticGrid_CloseDone
s_waitcnt lgkmcnt(0)                               // finish LDS reads before next persistent tile
s_barrier                                          // Sync before persistent re-entry
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_PersistentLoopStart, 4        // target branch offset
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_PersistentLoopStart
label_StaticGrid_CloseDone:
// persistent loop done, skip deferred blocks
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_KernelEnd, 4                  // target branch offset
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_KernelEnd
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
label_Fixup_E0_Deferred:
label_Fixup_E0_1:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=26 */
s_mov_b64 s[sgprSrdWS:sgprSrdWS+1], s[sgprAddressWS:sgprAddressWS+1]
s_mov_b32 s[sgprSrdWS+2], BufferOOB
s_mov_b32 s[sgprSrdWS+3], Srd127_96

s_mul_i32 s64, 0x2000, s9                          // Offset to correct partials tile (low word)
s_mul_hi_u32 s8, 0x2000, s9                        // partials tile offset (high word) for 64-bit SRD
s_add_u32 s[sgprSrdWS+0], s[sgprSrdWS+0], s64      // add lo to SRD
s_addc_u32 s[sgprSrdWS+1], s[sgprSrdWS+1], s8      // add hi (offset high word + lo carry) to SRD
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 */

/******************************************/
/* Fixup Batch #0 (d1,d0,vc1,vc0) =       */
/*      (0,0,0,0:vw4); (1,0,0,0:vw4); (2,0,0,0:vw4); (3,0,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_lshlrev_b32 v23, 4, v[vgprSerial]                // v23 = v[vgprSerial] * 16
s_mov_b32 s64, 0                                   // Init sgpr offset
buffer_load_dwordx4 v[56:59], v23, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 2048                           // Inc sgpr offset
buffer_load_dwordx4 v[60:63], v23, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 2048                           // Inc sgpr offset
buffer_load_dwordx4 v[64:67], v23, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 2048                           // Inc sgpr offset
buffer_load_dwordx4 v[68:71], v23, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
v_mov_b32 v[vgprValuC+-4], v28                     // copy MI out reg to vreg[0]
v_mov_b32 v[vgprValuC+-3], v29                     // copy MI out reg to vreg[1]
v_mov_b32 v[vgprValuC+-2], v30                     // copy MI out reg to vreg[2]
v_mov_b32 v[vgprValuC+-1], v31                     // copy MI out reg to vreg[3]
v_mov_b32 v[vgprValuC+16], v32                     // copy MI out reg to vreg[4]
v_mov_b32 v[vgprValuC+17], v33                     // copy MI out reg to vreg[5]
v_mov_b32 v[vgprValuC+18], v34                     // copy MI out reg to vreg[6]
v_mov_b32 v[vgprValuC+19], v35                     // copy MI out reg to vreg[7]
v_mov_b32 v[vgprValuC+20], v36                     // copy MI out reg to vreg[8]
v_mov_b32 v[vgprValuC+21], v37                     // copy MI out reg to vreg[9]
v_mov_b32 v[vgprValuC+22], v38                     // copy MI out reg to vreg[10]
v_mov_b32 v[vgprValuC+23], v39                     // copy MI out reg to vreg[11]
v_mov_b32 v[vgprValuC+24], v40                     // copy MI out reg to vreg[12]
v_mov_b32 v[vgprValuC+25], v41                     // copy MI out reg to vreg[13]
v_mov_b32 v[vgprValuC+26], v42                     // copy MI out reg to vreg[14]
v_mov_b32 v[vgprValuC+27], v43                     // copy MI out reg to vreg[15]

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16

s_waitcnt vmcnt(3)                                 // wait C (interleaved) 3 = 4 - 0 + 0 - 1
v_add_f32 v[vgprValuC+-4], v[vgprValuC+-4], v56    // accum partials
v_add_f32 v[vgprValuC+-3], v[vgprValuC+-3], v57    // accum partials
v_add_f32 v[vgprValuC+-2], v[vgprValuC+-2], v58    // accum partials
v_add_f32 v[vgprValuC+-1], v[vgprValuC+-1], v59    // accum partials

s_waitcnt vmcnt(2)                                 // wait C (interleaved) 2 = 4 - 1 + 0 - 1
v_add_f32 v[vgprValuC+16], v[vgprValuC+16], v60    // accum partials
v_add_f32 v[vgprValuC+17], v[vgprValuC+17], v61    // accum partials
v_add_f32 v[vgprValuC+18], v[vgprValuC+18], v62    // accum partials
v_add_f32 v[vgprValuC+19], v[vgprValuC+19], v63    // accum partials

s_waitcnt vmcnt(1)                                 // wait C (interleaved) 1 = 4 - 2 + 0 - 1
v_add_f32 v[vgprValuC+20], v[vgprValuC+20], v64    // accum partials
v_add_f32 v[vgprValuC+21], v[vgprValuC+21], v65    // accum partials
v_add_f32 v[vgprValuC+22], v[vgprValuC+22], v66    // accum partials
v_add_f32 v[vgprValuC+23], v[vgprValuC+23], v67    // accum partials

s_waitcnt vmcnt(0)                                 // wait C (interleaved) 0 = 4 - 3 + 0 - 1
v_add_f32 v[vgprValuC+24], v[vgprValuC+24], v68    // accum partials
v_add_f32 v[vgprValuC+25], v[vgprValuC+25], v69    // accum partials
v_add_f32 v[vgprValuC+26], v[vgprValuC+26], v70    // accum partials
v_add_f32 v[vgprValuC+27], v[vgprValuC+27], v71    // accum partials
v_mov_b32 v28, v[vgprValuC+-4]                     // copy vreg[0] to MI out reg
v_mov_b32 v29, v[vgprValuC+-3]                     // copy vreg[1] to MI out reg
v_mov_b32 v30, v[vgprValuC+-2]                     // copy vreg[2] to MI out reg
v_mov_b32 v31, v[vgprValuC+-1]                     // copy vreg[3] to MI out reg
v_mov_b32 v32, v[vgprValuC+16]                     // copy vreg[4] to MI out reg
v_mov_b32 v33, v[vgprValuC+17]                     // copy vreg[5] to MI out reg
v_mov_b32 v34, v[vgprValuC+18]                     // copy vreg[6] to MI out reg
v_mov_b32 v35, v[vgprValuC+19]                     // copy vreg[7] to MI out reg
v_mov_b32 v36, v[vgprValuC+20]                     // copy vreg[8] to MI out reg
v_mov_b32 v37, v[vgprValuC+21]                     // copy vreg[9] to MI out reg
v_mov_b32 v38, v[vgprValuC+22]                     // copy vreg[10] to MI out reg
v_mov_b32 v39, v[vgprValuC+23]                     // copy vreg[11] to MI out reg
v_mov_b32 v40, v[vgprValuC+24]                     // copy vreg[12] to MI out reg
v_mov_b32 v41, v[vgprValuC+25]                     // copy vreg[13] to MI out reg
v_mov_b32 v42, v[vgprValuC+26]                     // copy vreg[14] to MI out reg
v_mov_b32 v43, v[vgprValuC+27]                     // copy vreg[15] to MI out reg
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// return from deferred fixup block
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_Fixup_E0_Deferred_Return, 4   // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_FixupDeferredReturnDir        // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_Fixup_E0_Deferred_Return
label_FixupDeferredReturnDir:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_Fixup_E0_Deferred_Return
label_GW_B0_FD0_VW1_Then_Deferred:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1); (0,0,0,2:vw1); (0,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v26, v11, v8, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v14, v26, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v27, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v14, v27, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v44, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v14, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3)] */
v_mov_b32 v[vgprValuC+-13], v[vgprValuC+0]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-5], v[vgprValuC+1]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-4], v[vgprValuC+2]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-3], v[vgprValuC+3]          // Rearrange MI out reg

/* apply mask, calc new C and issue writes */
buffer_store_dword v15, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v23, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v24, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v25, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1); (1,0,0,2:vw1); (1,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v26, v11, v8, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v14, v26, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v27, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v14, v27, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v44, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v14, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 0, 2), (1, 0, 0, 3)] */
v_mov_b32 v[vgprValuC+-13], v[vgprValuC+4]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-5], v[vgprValuC+5]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-4], v[vgprValuC+6]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-3], v[vgprValuC+7]          // Rearrange MI out reg

/* apply mask, calc new C and issue writes */
buffer_store_dword v15, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v23, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v24, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v25, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (2,0,0,0:vw1); (2,0,0,1:vw1); (2,0,0,2:vw1); (2,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v26, v11, v8, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v14, v26, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v27, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v14, v27, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v44, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v14, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(2, 0, 0, 0), (2, 0, 0, 1), (2, 0, 0, 2), (2, 0, 0, 3)] */
v_mov_b32 v[vgprValuC+-13], v[vgprValuC+8]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-5], v[vgprValuC+9]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-4], v[vgprValuC+10]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-3], v[vgprValuC+11]         // Rearrange MI out reg

/* apply mask, calc new C and issue writes */
buffer_store_dword v15, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v23, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v24, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v25, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (3,0,0,0:vw1); (3,0,0,1:vw1); (3,0,0,2:vw1); (3,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v26, v11, v8, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v14, v26, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v27, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v14, v27, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v44, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v14, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v11, v12, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(3, 0, 0, 0), (3, 0, 0, 1), (3, 0, 0, 2), (3, 0, 0, 3)] */
v_mov_b32 v[vgprValuC+-13], v[vgprValuC+12]        // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-5], v[vgprValuC+13]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-4], v[vgprValuC+14]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-3], v[vgprValuC+15]         // Rearrange MI out reg

/* apply mask, calc new C and issue writes */
buffer_store_dword v15, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v23, v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v24, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v25, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW1_Then_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir             // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return
label_DeferredReturnDir:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return
label_GW_B0_FD0_VW4_Then_Deferred_3:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4); (2,0,0,0:vw4); (3,0,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v15, v11, v8, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v15, v14, v15, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v23, v11, v8, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v14, v23, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v56, v11, v8, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v56, v14, v56, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v57, v11, v8, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v57, v14, v57, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0), (3, 0, 0, 0)] */
v_mov_b32 v[vgprValuC+-4], v[vgprValuC+0]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-3], v[vgprValuC+1]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-2], v[vgprValuC+2]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-1], v[vgprValuC+3]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+16], v[vgprValuC+4]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+17], v[vgprValuC+5]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+18], v[vgprValuC+6]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+19], v[vgprValuC+7]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+20], v[vgprValuC+8]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+21], v[vgprValuC+9]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+22], v[vgprValuC+10]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+23], v[vgprValuC+11]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+24], v[vgprValuC+12]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+25], v[vgprValuC+13]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+26], v[vgprValuC+14]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+27], v[vgprValuC+15]         // Rearrange MI out reg

/* apply mask, calc new C and issue writes */
buffer_store_dwordx4 v[24:27], v15, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dwordx4 v[44:47], v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dwordx4 v[48:51], v56, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dwordx4 v[52:55], v57, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW4_Then_Deferred_Return_3, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_1           // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_3
label_DeferredReturnDir_1:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_3
label_GW_B1_FD0_VW1_Then_Deferred:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1); (0,0,0,2:vw1); (0,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v10, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v26, v45, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v46, v8, s72
v_lshlrev_b32 v46, 0x2, v46                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v27, v46 offset:0                      // load Bias
ds_read_b32 v44, v46 offset:512                    // load scaleAlpha
v_add_lshl_u32 v45, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v50, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v14, v50, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v47, v50, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v51, v12, s72
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:512                    // load scaleAlpha
v_add_lshl_u32 v50, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v14, v50, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v55, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v14, v55, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v52, v55, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v56, v12, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:512                    // load scaleAlpha
v_add_lshl_u32 v55, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v14, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v60, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v14, v60, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v57, v60, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v61, v12, s72
v_lshlrev_b32 v61, 0x2, v61                        // Bias address scaled by BPE
ds_read_b32 v58, v61 offset:0                      // load Bias
ds_read_b32 v59, v61 offset:512                    // load scaleAlpha
v_add_lshl_u32 v60, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v14, v60, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+-13], s[sgprAlpha], v[vgprValuC+0] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-5], s[sgprAlpha], v[vgprValuC+1] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-4], s[sgprAlpha], v[vgprValuC+2] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-3], s[sgprAlpha], v[vgprValuC+3] // Multiply MI out reg with alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+-13], v44, v[vgprValuC+-13]  // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v26 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-13], v12, s[sgprBeta]      // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-13], v27, v[vgprValuC+-13]  // C += bias
v_cvt_pk_bf16_f32 v15, v[vgprValuC+-13], v[vgprValuC+-13] // convert C to bf16 in gwvw==1
buffer_store_short v15, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-5], v49, v[vgprValuC+-5]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v47 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-5], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-5], v48, v[vgprValuC+-5]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+-5], v[vgprValuC+-5] // convert C to bf16 in gwvw==1
buffer_store_short v23, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-4], v54, v[vgprValuC+-4]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v52 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-4], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-4], v53, v[vgprValuC+-4]    // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+-4], v[vgprValuC+-4] // convert C to bf16 in gwvw==1
buffer_store_short v24, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-3], v59, v[vgprValuC+-3]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v57 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-3], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-3], v58, v[vgprValuC+-3]    // C += bias
v_cvt_pk_bf16_f32 v25, v[vgprValuC+-3], v[vgprValuC+-3] // convert C to bf16 in gwvw==1
buffer_store_short v25, v60, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1); (1,0,0,2:vw1); (1,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v10, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v26, v45, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v46, v8, s72
v_lshlrev_b32 v46, 0x2, v46                        // Bias address scaled by BPE
ds_read_b32 v27, v46 offset:0                      // load Bias
ds_read_b32 v44, v46 offset:512                    // load scaleAlpha
v_add_lshl_u32 v45, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v50, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v14, v50, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v47, v50, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v51, v12, s72
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:512                    // load scaleAlpha
v_add_lshl_u32 v50, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v14, v50, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v55, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v14, v55, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v52, v55, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v56, v12, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:512                    // load scaleAlpha
v_add_lshl_u32 v55, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v14, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v60, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v14, v60, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v57, v60, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v61, v12, s72
v_lshlrev_b32 v61, 0x2, v61                        // Bias address scaled by BPE
ds_read_b32 v58, v61 offset:0                      // load Bias
ds_read_b32 v59, v61 offset:512                    // load scaleAlpha
v_add_lshl_u32 v60, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v14, v60, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+-13], s[sgprAlpha], v[vgprValuC+4] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-5], s[sgprAlpha], v[vgprValuC+5] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-4], s[sgprAlpha], v[vgprValuC+6] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-3], s[sgprAlpha], v[vgprValuC+7] // Multiply MI out reg with alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+-13], v44, v[vgprValuC+-13]  // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v26 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-13], v12, s[sgprBeta]      // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-13], v27, v[vgprValuC+-13]  // C += bias
v_cvt_pk_bf16_f32 v15, v[vgprValuC+-13], v[vgprValuC+-13] // convert C to bf16 in gwvw==1
buffer_store_short v15, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-5], v49, v[vgprValuC+-5]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v47 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-5], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-5], v48, v[vgprValuC+-5]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+-5], v[vgprValuC+-5] // convert C to bf16 in gwvw==1
buffer_store_short v23, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-4], v54, v[vgprValuC+-4]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v52 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-4], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-4], v53, v[vgprValuC+-4]    // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+-4], v[vgprValuC+-4] // convert C to bf16 in gwvw==1
buffer_store_short v24, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-3], v59, v[vgprValuC+-3]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v57 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-3], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-3], v58, v[vgprValuC+-3]    // C += bias
v_cvt_pk_bf16_f32 v25, v[vgprValuC+-3], v[vgprValuC+-3] // convert C to bf16 in gwvw==1
buffer_store_short v25, v60, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (2,0,0,0:vw1); (2,0,0,1:vw1); (2,0,0,2:vw1); (2,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v10, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v26, v45, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v46, v8, s72
v_lshlrev_b32 v46, 0x2, v46                        // Bias address scaled by BPE
ds_read_b32 v27, v46 offset:0                      // load Bias
ds_read_b32 v44, v46 offset:512                    // load scaleAlpha
v_add_lshl_u32 v45, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v50, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v14, v50, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v47, v50, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v51, v12, s72
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:512                    // load scaleAlpha
v_add_lshl_u32 v50, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v14, v50, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v55, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v14, v55, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v52, v55, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v56, v12, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:512                    // load scaleAlpha
v_add_lshl_u32 v55, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v14, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v60, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v14, v60, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v57, v60, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v61, v12, s72
v_lshlrev_b32 v61, 0x2, v61                        // Bias address scaled by BPE
ds_read_b32 v58, v61 offset:0                      // load Bias
ds_read_b32 v59, v61 offset:512                    // load scaleAlpha
v_add_lshl_u32 v60, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v14, v60, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(2, 0, 0, 0), (2, 0, 0, 1), (2, 0, 0, 2), (2, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+-13], s[sgprAlpha], v[vgprValuC+8] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-5], s[sgprAlpha], v[vgprValuC+9] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-4], s[sgprAlpha], v[vgprValuC+10] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-3], s[sgprAlpha], v[vgprValuC+11] // Multiply MI out reg with alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+-13], v44, v[vgprValuC+-13]  // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v26 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-13], v12, s[sgprBeta]      // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-13], v27, v[vgprValuC+-13]  // C += bias
v_cvt_pk_bf16_f32 v15, v[vgprValuC+-13], v[vgprValuC+-13] // convert C to bf16 in gwvw==1
buffer_store_short v15, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-5], v49, v[vgprValuC+-5]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v47 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-5], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-5], v48, v[vgprValuC+-5]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+-5], v[vgprValuC+-5] // convert C to bf16 in gwvw==1
buffer_store_short v23, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-4], v54, v[vgprValuC+-4]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v52 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-4], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-4], v53, v[vgprValuC+-4]    // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+-4], v[vgprValuC+-4] // convert C to bf16 in gwvw==1
buffer_store_short v24, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-3], v59, v[vgprValuC+-3]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v57 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-3], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-3], v58, v[vgprValuC+-3]    // C += bias
v_cvt_pk_bf16_f32 v25, v[vgprValuC+-3], v[vgprValuC+-3] // convert C to bf16 in gwvw==1
buffer_store_short v25, v60, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (3,0,0,0:vw1); (3,0,0,1:vw1); (3,0,0,2:vw1); (3,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v10, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v26, v45, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v46, v8, s72
v_lshlrev_b32 v46, 0x2, v46                        // Bias address scaled by BPE
ds_read_b32 v27, v46 offset:0                      // load Bias
ds_read_b32 v44, v46 offset:512                    // load scaleAlpha
v_add_lshl_u32 v45, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v14, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v50, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v14, v50, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v47, v50, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v51, v12, s72
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:512                    // load scaleAlpha
v_add_lshl_u32 v50, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v14, v50, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v55, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v14, v55, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v52, v55, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v56, v12, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:512                    // load scaleAlpha
v_add_lshl_u32 v55, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v14, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v60, v10, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v14, v60, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_short_d16 v57, v60, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v61, v12, s72
v_lshlrev_b32 v61, 0x2, v61                        // Bias address scaled by BPE
ds_read_b32 v58, v61 offset:0                      // load Bias
ds_read_b32 v59, v61 offset:512                    // load scaleAlpha
v_add_lshl_u32 v60, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v14, v60, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(3, 0, 0, 0), (3, 0, 0, 1), (3, 0, 0, 2), (3, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+-13], s[sgprAlpha], v[vgprValuC+12] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-5], s[sgprAlpha], v[vgprValuC+13] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-4], s[sgprAlpha], v[vgprValuC+14] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-3], s[sgprAlpha], v[vgprValuC+15] // Multiply MI out reg with alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+-13], v44, v[vgprValuC+-13]  // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v26 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-13], v12, s[sgprBeta]      // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-13], v27, v[vgprValuC+-13]  // C += bias
v_cvt_pk_bf16_f32 v15, v[vgprValuC+-13], v[vgprValuC+-13] // convert C to bf16 in gwvw==1
buffer_store_short v15, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-5], v49, v[vgprValuC+-5]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v47 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-5], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-5], v48, v[vgprValuC+-5]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+-5], v[vgprValuC+-5] // convert C to bf16 in gwvw==1
buffer_store_short v23, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-4], v54, v[vgprValuC+-4]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v52 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-4], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-4], v53, v[vgprValuC+-4]    // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+-4], v[vgprValuC+-4] // convert C to bf16 in gwvw==1
buffer_store_short v24, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-3], v59, v[vgprValuC+-3]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v12, v57 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-3], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+-3], v58, v[vgprValuC+-3]    // C += bias
v_cvt_pk_bf16_f32 v25, v[vgprValuC+-3], v[vgprValuC+-3] // convert C to bf16 in gwvw==1
buffer_store_short v25, v60, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B1_FD0_VW1_Then_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_2           // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred_Return
label_DeferredReturnDir_2:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred_Return
label_GW_B1_FD0_VW4_Then_Deferred:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4); (2,0,0,0:vw4); (3,0,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v15, v10, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v15, v14, v15, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_dwordx2 v[56:57], v15, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v8, s72
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[60:63], v23 offset:0                // load Bias
ds_read_b128 v[64:67], v23 offset:512              // load scaleAlpha
v_add_lshl_u32 v15, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v15, v14, v15, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v68, v10, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v68, v14, v68, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_dwordx2 v[58:59], v68, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v69, v8, s72
v_lshlrev_b32 v69, 0x2, v69                        // Bias address scaled by BPE
v_add_lshl_u32 v68, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v68, v14, v68, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v72, v10, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v72, v14, v72, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_dwordx2 v[70:71], v72, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v73, v8, s72
v_lshlrev_b32 v73, 0x2, v73                        // Bias address scaled by BPE
v_add_lshl_u32 v72, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v72, v14, v72, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v76, v10, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v76, v14, v76, s[76:77]              // LDC clip if OOB. offset
s_nop 1                                            // gfx950 pilot dependency issue spacing
buffer_load_dwordx2 v[74:75], v76, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v77, v8, s72
v_lshlrev_b32 v77, 0x2, v77                        // Bias address scaled by BPE
v_add_lshl_u32 v76, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v76, v14, v76, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0), (3, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+-4], s[sgprAlpha], v[vgprValuC+0] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-3], s[sgprAlpha], v[vgprValuC+1] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-2], s[sgprAlpha], v[vgprValuC+2] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-1], s[sgprAlpha], v[vgprValuC+3] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+16], s[sgprAlpha], v[vgprValuC+4] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+17], s[sgprAlpha], v[vgprValuC+5] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+18], s[sgprAlpha], v[vgprValuC+6] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+7] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+20], s[sgprAlpha], v[vgprValuC+8] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+21], s[sgprAlpha], v[vgprValuC+9] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+22], s[sgprAlpha], v[vgprValuC+10] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+23], s[sgprAlpha], v[vgprValuC+11] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+24], s[sgprAlpha], v[vgprValuC+12] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+25], s[sgprAlpha], v[vgprValuC+13] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+26], s[sgprAlpha], v[vgprValuC+14] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+27], s[sgprAlpha], v[vgprValuC+15] // Multiply MI out reg with alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+-4:vgprValuC+-4+1], v[64:65], v[vgprValuC+-4:vgprValuC+-4+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+-2:vgprValuC+-2+1], v[66:67], v[vgprValuC+-2:vgprValuC+-2+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_cvt_f32_bf16 v12, v56 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-4], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v56 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-3], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v57 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-2], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v57 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+-1], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+-4:vgprValuC+-4+1], v[60:61], v[vgprValuC+-4:vgprValuC+-4+1] // C += bias
v_pk_add_f32 v[vgprValuC+-2:vgprValuC+-2+1], v[62:63], v[vgprValuC+-2:vgprValuC+-2+1] // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+-4], v[vgprValuC+-3] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+-2], v[vgprValuC+-1] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v15, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[64:65], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[66:67], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_cvt_f32_bf16 v12, v58 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v58 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v59 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v59 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[60:61], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[62:63], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_cvt_pk_bf16_f32 v44, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v45, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[44:45], v68, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[64:65], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[66:67], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_cvt_f32_bf16 v12, v70 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v70 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v71 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v71 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[60:61], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[62:63], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_cvt_pk_bf16_f32 v48, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v49, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[48:49], v72, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[64:65], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(64)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[66:67], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(64)(2)
v_cvt_f32_bf16 v12, v74 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v74 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v75 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v12, v75 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v12, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[60:61], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[62:63], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_cvt_pk_bf16_f32 v52, v[vgprValuC+24], v[vgprValuC+25] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v53, v[vgprValuC+26], v[vgprValuC+27] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[52:53], v76, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B1_FD0_VW4_Then_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_3           // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred_Return
label_DeferredReturnDir_3:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred_Return
label_GW_B0_FD0_VW1_Then_Deferred_1:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1); (0,0,0,2:vw1); (0,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v45, v8, s72
v_lshlrev_b32 v45, 0x2, v45                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v26, v45 offset:0                      // load Bias
ds_read_b32 v27, v45 offset:512                    // load scaleAlpha
v_add_lshl_u32 v44, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v14, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v49, v12, s72
v_lshlrev_b32 v49, 0x2, v49                        // Bias address scaled by BPE
ds_read_b32 v46, v49 offset:0                      // load Bias
ds_read_b32 v47, v49 offset:512                    // load scaleAlpha
v_add_lshl_u32 v48, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v48, v14, v48, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v53, v12, s72
v_lshlrev_b32 v53, 0x2, v53                        // Bias address scaled by BPE
ds_read_b32 v50, v53 offset:0                      // load Bias
ds_read_b32 v51, v53 offset:512                    // load scaleAlpha
v_add_lshl_u32 v52, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v14, v52, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v57, v12, s72
v_lshlrev_b32 v57, 0x2, v57                        // Bias address scaled by BPE
ds_read_b32 v54, v57 offset:0                      // load Bias
ds_read_b32 v55, v57 offset:512                    // load scaleAlpha
v_add_lshl_u32 v56, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v56, v14, v56, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+-13], s[sgprAlpha], v[vgprValuC+0] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-5], s[sgprAlpha], v[vgprValuC+1] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-4], s[sgprAlpha], v[vgprValuC+2] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-3], s[sgprAlpha], v[vgprValuC+3] // Multiply MI out reg with alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+-13], v27, v[vgprValuC+-13]  // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-13], v26, v[vgprValuC+-13]  // C += bias
v_cvt_pk_bf16_f32 v15, v[vgprValuC+-13], v[vgprValuC+-13] // convert C to bf16 in gwvw==1
buffer_store_short v15, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-5], v47, v[vgprValuC+-5]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-5], v46, v[vgprValuC+-5]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+-5], v[vgprValuC+-5] // convert C to bf16 in gwvw==1
buffer_store_short v23, v48, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-4], v51, v[vgprValuC+-4]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-4], v50, v[vgprValuC+-4]    // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+-4], v[vgprValuC+-4] // convert C to bf16 in gwvw==1
buffer_store_short v24, v52, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-3], v55, v[vgprValuC+-3]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-3], v54, v[vgprValuC+-3]    // C += bias
v_cvt_pk_bf16_f32 v25, v[vgprValuC+-3], v[vgprValuC+-3] // convert C to bf16 in gwvw==1
buffer_store_short v25, v56, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1); (1,0,0,2:vw1); (1,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v45, v8, s72
v_lshlrev_b32 v45, 0x2, v45                        // Bias address scaled by BPE
ds_read_b32 v26, v45 offset:0                      // load Bias
ds_read_b32 v27, v45 offset:512                    // load scaleAlpha
v_add_lshl_u32 v44, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v14, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v49, v12, s72
v_lshlrev_b32 v49, 0x2, v49                        // Bias address scaled by BPE
ds_read_b32 v46, v49 offset:0                      // load Bias
ds_read_b32 v47, v49 offset:512                    // load scaleAlpha
v_add_lshl_u32 v48, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v48, v14, v48, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v53, v12, s72
v_lshlrev_b32 v53, 0x2, v53                        // Bias address scaled by BPE
ds_read_b32 v50, v53 offset:0                      // load Bias
ds_read_b32 v51, v53 offset:512                    // load scaleAlpha
v_add_lshl_u32 v52, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v14, v52, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v57, v12, s72
v_lshlrev_b32 v57, 0x2, v57                        // Bias address scaled by BPE
ds_read_b32 v54, v57 offset:0                      // load Bias
ds_read_b32 v55, v57 offset:512                    // load scaleAlpha
v_add_lshl_u32 v56, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v56, v14, v56, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+-13], s[sgprAlpha], v[vgprValuC+4] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-5], s[sgprAlpha], v[vgprValuC+5] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-4], s[sgprAlpha], v[vgprValuC+6] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-3], s[sgprAlpha], v[vgprValuC+7] // Multiply MI out reg with alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+-13], v27, v[vgprValuC+-13]  // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-13], v26, v[vgprValuC+-13]  // C += bias
v_cvt_pk_bf16_f32 v15, v[vgprValuC+-13], v[vgprValuC+-13] // convert C to bf16 in gwvw==1
buffer_store_short v15, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-5], v47, v[vgprValuC+-5]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-5], v46, v[vgprValuC+-5]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+-5], v[vgprValuC+-5] // convert C to bf16 in gwvw==1
buffer_store_short v23, v48, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-4], v51, v[vgprValuC+-4]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-4], v50, v[vgprValuC+-4]    // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+-4], v[vgprValuC+-4] // convert C to bf16 in gwvw==1
buffer_store_short v24, v52, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-3], v55, v[vgprValuC+-3]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-3], v54, v[vgprValuC+-3]    // C += bias
v_cvt_pk_bf16_f32 v25, v[vgprValuC+-3], v[vgprValuC+-3] // convert C to bf16 in gwvw==1
buffer_store_short v25, v56, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (2,0,0,0:vw1); (2,0,0,1:vw1); (2,0,0,2:vw1); (2,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v45, v8, s72
v_lshlrev_b32 v45, 0x2, v45                        // Bias address scaled by BPE
ds_read_b32 v26, v45 offset:0                      // load Bias
ds_read_b32 v27, v45 offset:512                    // load scaleAlpha
v_add_lshl_u32 v44, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v14, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v49, v12, s72
v_lshlrev_b32 v49, 0x2, v49                        // Bias address scaled by BPE
ds_read_b32 v46, v49 offset:0                      // load Bias
ds_read_b32 v47, v49 offset:512                    // load scaleAlpha
v_add_lshl_u32 v48, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v48, v14, v48, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v53, v12, s72
v_lshlrev_b32 v53, 0x2, v53                        // Bias address scaled by BPE
ds_read_b32 v50, v53 offset:0                      // load Bias
ds_read_b32 v51, v53 offset:512                    // load scaleAlpha
v_add_lshl_u32 v52, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v14, v52, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v57, v12, s72
v_lshlrev_b32 v57, 0x2, v57                        // Bias address scaled by BPE
ds_read_b32 v54, v57 offset:0                      // load Bias
ds_read_b32 v55, v57 offset:512                    // load scaleAlpha
v_add_lshl_u32 v56, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v56, v14, v56, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(2, 0, 0, 0), (2, 0, 0, 1), (2, 0, 0, 2), (2, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+-13], s[sgprAlpha], v[vgprValuC+8] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-5], s[sgprAlpha], v[vgprValuC+9] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-4], s[sgprAlpha], v[vgprValuC+10] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-3], s[sgprAlpha], v[vgprValuC+11] // Multiply MI out reg with alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+-13], v27, v[vgprValuC+-13]  // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-13], v26, v[vgprValuC+-13]  // C += bias
v_cvt_pk_bf16_f32 v15, v[vgprValuC+-13], v[vgprValuC+-13] // convert C to bf16 in gwvw==1
buffer_store_short v15, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-5], v47, v[vgprValuC+-5]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-5], v46, v[vgprValuC+-5]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+-5], v[vgprValuC+-5] // convert C to bf16 in gwvw==1
buffer_store_short v23, v48, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-4], v51, v[vgprValuC+-4]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-4], v50, v[vgprValuC+-4]    // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+-4], v[vgprValuC+-4] // convert C to bf16 in gwvw==1
buffer_store_short v24, v52, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-3], v55, v[vgprValuC+-3]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-3], v54, v[vgprValuC+-3]    // C += bias
v_cvt_pk_bf16_f32 v25, v[vgprValuC+-3], v[vgprValuC+-3] // convert C to bf16 in gwvw==1
buffer_store_short v25, v56, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (3,0,0,0:vw1); (3,0,0,1:vw1); (3,0,0,2:vw1); (3,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v45, v8, s72
v_lshlrev_b32 v45, 0x2, v45                        // Bias address scaled by BPE
ds_read_b32 v26, v45 offset:0                      // load Bias
ds_read_b32 v27, v45 offset:512                    // load scaleAlpha
v_add_lshl_u32 v44, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v14, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,1) */
v_add_co_u32 v12, vcc, v8, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v49, v12, s72
v_lshlrev_b32 v49, 0x2, v49                        // Bias address scaled by BPE
ds_read_b32 v46, v49 offset:0                      // load Bias
ds_read_b32 v47, v49 offset:512                    // load scaleAlpha
v_add_lshl_u32 v48, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v48, v14, v48, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,2) */
v_add_co_u32 v12, vcc, v8, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v53, v12, s72
v_lshlrev_b32 v53, 0x2, v53                        // Bias address scaled by BPE
ds_read_b32 v50, v53 offset:0                      // load Bias
ds_read_b32 v51, v53 offset:512                    // load scaleAlpha
v_add_lshl_u32 v52, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v52, v14, v52, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,3) */
v_add_co_u32 v12, vcc, v8, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v12, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v57, v12, s72
v_lshlrev_b32 v57, 0x2, v57                        // Bias address scaled by BPE
ds_read_b32 v54, v57 offset:0                      // load Bias
ds_read_b32 v55, v57 offset:512                    // load scaleAlpha
v_add_lshl_u32 v56, v11, v12, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v56, v14, v56, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(3, 0, 0, 0), (3, 0, 0, 1), (3, 0, 0, 2), (3, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+-13], s[sgprAlpha], v[vgprValuC+12] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-5], s[sgprAlpha], v[vgprValuC+13] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-4], s[sgprAlpha], v[vgprValuC+14] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-3], s[sgprAlpha], v[vgprValuC+15] // Multiply MI out reg with alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+-13], v27, v[vgprValuC+-13]  // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-13], v26, v[vgprValuC+-13]  // C += bias
v_cvt_pk_bf16_f32 v15, v[vgprValuC+-13], v[vgprValuC+-13] // convert C to bf16 in gwvw==1
buffer_store_short v15, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-5], v47, v[vgprValuC+-5]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-5], v46, v[vgprValuC+-5]    // C += bias
v_cvt_pk_bf16_f32 v23, v[vgprValuC+-5], v[vgprValuC+-5] // convert C to bf16 in gwvw==1
buffer_store_short v23, v48, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-4], v51, v[vgprValuC+-4]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-4], v50, v[vgprValuC+-4]    // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+-4], v[vgprValuC+-4] // convert C to bf16 in gwvw==1
buffer_store_short v24, v52, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+-3], v55, v[vgprValuC+-3]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+-3], v54, v[vgprValuC+-3]    // C += bias
v_cvt_pk_bf16_f32 v25, v[vgprValuC+-3], v[vgprValuC+-3] // convert C to bf16 in gwvw==1
buffer_store_short v25, v56, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW1_Then_Deferred_Return_1, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_4           // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return_1
label_DeferredReturnDir_4:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return_1
label_GW_B0_FD0_VW4_Then_Deferred_4:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4); (2,0,0,0:vw4); (3,0,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v14, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v8, s72
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[56:59], v23 offset:0                // load Bias
ds_read_b128 v[60:63], v23 offset:512              // load scaleAlpha
v_add_lshl_u32 v15, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v15, v14, v15, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v65, v8, s72
v_lshlrev_b32 v65, 0x2, v65                        // Bias address scaled by BPE
v_add_lshl_u32 v64, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v64, v14, v64, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v67, v8, s72
v_lshlrev_b32 v67, 0x2, v67                        // Bias address scaled by BPE
v_add_lshl_u32 v66, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v66, v14, v66, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v9, vcc, v9, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v10, v10, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v8, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v9, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 32, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v69, v8, s72
v_lshlrev_b32 v69, 0x2, v69                        // Bias address scaled by BPE
v_add_lshl_u32 v68, v11, v8, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v68, v14, v68, s[76:77]              // LDD clip if OOB. offset

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0), (3, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+-4], s[sgprAlpha], v[vgprValuC+0] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-3], s[sgprAlpha], v[vgprValuC+1] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-2], s[sgprAlpha], v[vgprValuC+2] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+-1], s[sgprAlpha], v[vgprValuC+3] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+16], s[sgprAlpha], v[vgprValuC+4] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+17], s[sgprAlpha], v[vgprValuC+5] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+18], s[sgprAlpha], v[vgprValuC+6] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+7] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+20], s[sgprAlpha], v[vgprValuC+8] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+21], s[sgprAlpha], v[vgprValuC+9] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+22], s[sgprAlpha], v[vgprValuC+10] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+23], s[sgprAlpha], v[vgprValuC+11] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+24], s[sgprAlpha], v[vgprValuC+12] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+25], s[sgprAlpha], v[vgprValuC+13] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+26], s[sgprAlpha], v[vgprValuC+14] // Multiply MI out reg with alpha
v_mul_f32 v[vgprValuC+27], s[sgprAlpha], v[vgprValuC+15] // Multiply MI out reg with alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+-4:vgprValuC+-4+1], v[60:61], v[vgprValuC+-4:vgprValuC+-4+1] // *= ScaleAlphaVecVMulPK(60)(0)
v_pk_mul_f32 v[vgprValuC+-2:vgprValuC+-2+1], v[62:63], v[vgprValuC+-2:vgprValuC+-2+1] // *= ScaleAlphaVecVMulPK(60)(2)
v_pk_add_f32 v[vgprValuC+-4:vgprValuC+-4+1], v[56:57], v[vgprValuC+-4:vgprValuC+-4+1] // C += bias
v_pk_add_f32 v[vgprValuC+-2:vgprValuC+-2+1], v[58:59], v[vgprValuC+-2:vgprValuC+-2+1] // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+-4], v[vgprValuC+-3] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+-2], v[vgprValuC+-1] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v15, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[60:61], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(60)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[62:63], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(60)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[56:57], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[58:59], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_cvt_pk_bf16_f32 v44, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v45, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[44:45], v64, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[60:61], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(60)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[62:63], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(60)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[56:57], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[58:59], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_cvt_pk_bf16_f32 v48, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v49, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[48:49], v66, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[60:61], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(60)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[62:63], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(60)(2)
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[56:57], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[58:59], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_cvt_pk_bf16_f32 v52, v[vgprValuC+24], v[vgprValuC+25] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v53, v[vgprValuC+26], v[vgprValuC+27] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[52:53], v68, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW4_Then_Deferred_Return_4, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_5           // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_4
label_DeferredReturnDir_5:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_4
label_GW_Partials_E0_Deferred:
v_readfirstlane_b32 s8, v7
s_mov_b64 s[sgprSrdWS:sgprSrdWS+1], s[sgprAddressWS:sgprAddressWS+1]
s_mov_b32 s[sgprSrdWS+2], BufferOOB
s_mov_b32 s[sgprSrdWS+3], Srd127_96

s_mul_i32 s9, 0x2000, s8                           // Offset to correct partials tile (low word)
s_mul_hi_u32 s38, 0x2000, s8                       // partials tile offset (high word) for 64-bit SRD
s_add_u32 s[sgprSrdWS+0], s[sgprSrdWS+0], s9       // add lo to SRD
s_addc_u32 s[sgprSrdWS+1], s[sgprSrdWS+1], s38     // add hi (offset high word + lo carry) to SRD

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 */

/******************************************/
/* Partials Write Batch #0 (d1,d0,vc1,vc0) = */
/*      (0,0,0,0:vw4); (1,0,0,0:vw4); (2,0,0,0:vw4); (3,0,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v[vgprValuC+24], v28                     // copy MI out reg to vreg[0]
v_mov_b32 v[vgprValuC+25], v29                     // copy MI out reg to vreg[1]
v_mov_b32 v[vgprValuC+26], v30                     // copy MI out reg to vreg[2]
v_mov_b32 v[vgprValuC+27], v31                     // copy MI out reg to vreg[3]
v_mov_b32 v[vgprValuC+44], v32                     // copy MI out reg to vreg[4]
v_mov_b32 v[vgprValuC+45], v33                     // copy MI out reg to vreg[5]
v_mov_b32 v[vgprValuC+46], v34                     // copy MI out reg to vreg[6]
v_mov_b32 v[vgprValuC+47], v35                     // copy MI out reg to vreg[7]
v_mov_b32 v[vgprValuC+48], v36                     // copy MI out reg to vreg[8]
v_mov_b32 v[vgprValuC+49], v37                     // copy MI out reg to vreg[9]
v_mov_b32 v[vgprValuC+50], v38                     // copy MI out reg to vreg[10]
v_mov_b32 v[vgprValuC+51], v39                     // copy MI out reg to vreg[11]
v_mov_b32 v[vgprValuC+52], v40                     // copy MI out reg to vreg[12]
v_mov_b32 v[vgprValuC+53], v41                     // copy MI out reg to vreg[13]
v_mov_b32 v[vgprValuC+54], v42                     // copy MI out reg to vreg[14]
v_mov_b32 v[vgprValuC+55], v43                     // copy MI out reg to vreg[15]

/* apply mask, calc new C and issue writes */
v_mov_b32 v17, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v18, 0x7fff0000                          // fp32 Nan
v_mov_b32 v19, 0x7fff                              // rounding bias for bfloat16
v_lshlrev_b32 v15, 4, v[vgprSerial]                // v15 = v[vgprSerial] * 16
s_mov_b32 s64, 0                                   // Init sgpr offset
buffer_store_dwordx4 v[52:55], v15, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 2048                           // Inc sgpr offset
buffer_store_dwordx4 v[72:75], v15, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 2048                           // Inc sgpr offset
buffer_store_dwordx4 v[76:79], v15, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 2048                           // Inc sgpr offset
buffer_store_dwordx4 v[80:83], v15, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_waitcnt vmcnt(0)                                 // release: wait for partials stores before flag
s_barrier                                          // store all data before setting flag
v_readfirstlane_b32 s8, v7
s_lshl_b32 s64, s8, 2                              // flag offset based on physical partial slot
v_readfirstlane_b32 s8, v[vgprSerial]              // Wave 0 updates flags
s_cmp_eq_u32 s8, 0                                 // Check for wave 0
s_cbranch_scc0 label_SK_SkipFlagSet                // Skip flag set
s_mov_b32 s8, 1                                    // flag data
v_mov_b32 v24, s8                                  // move flag value to vgpr
v_mov_b32 v25, 0                                   // zero vaddr offset
s_mov_b64 s[72:73], s[sgprAddressFlags:sgprAddressFlags+1]
s_mov_b32 s74, BufferOOB
s_mov_b32 s75, Srd127_96
s_sub_u32 s38, 0, exec_lo
s_subb_u32 s39, 0, exec_hi
s_and_saveexec_b64 s[38:39], s[38:39]
buffer_store_dword v24, v25, s[72:75], s64 offen offset:0 sc0 sc1 // set flag
s_waitcnt vmcnt(0)                                 // release: wait for partials stores before flag
s_mov_b64 exec, s[38:39]
label_SK_SkipFlagSet:
// jump to end
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_Partials_E0_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_PartialsDeferredReturnDir     // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_Partials_E0_Deferred_Return
label_PartialsDeferredReturnDir:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_Partials_E0_Deferred_Return
label_GW_B0_Deferred:
.set sgprAddressScaleA, UNDEF
.set sgprAddressScaleB, UNDEF
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprSrdScaleAlphaVec, UNDEF

/* hoisted 16bit dwordx4 store lane math (wave-invariant, once per store) */
v_and_b32 v21, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v21, 4, v21                          // lane_group = lane_id >> 4
v_lshlrev_b32 v21, 3, v21                          // vgprLaneGroupDelta = lane_group * 8
v_lshrrev_b32 v20, 3, v21                          // lane_group = vgprLaneGroupDelta >> 3
v_and_b32 v20, 1, v20                              // lane_group & 1
v_mul_lo_u32 v20, v20, 24                          // (lane_group&1)*12 rows = permlane16 row-byte delta
label_GW_B0_MB:
label_GW_B0_FD0_MB:

/* Edge/NonEdge store path check (M): Size % 32 > 0 -> Edge store; else -> NonEdge store */
s_and_b32 s64, 31, s[sgprSizeI]                    // s64 = s[sgprSizeI] % 32
s_add_u32 s65, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s65                // wg0 >= nwg0-1 ?
s_cselect_b32 s64, s64, 0                          // set rem
s_cmpk_gt_u32 s64, 0                               // rem > 0
s_cbranch_scc1 label_GW_B0_FD0_VW4_MB_Else         // jump if edges required

/* Edge/NonEdge store path check (N (isSize1)): Size % 64 > 0 -> Edge store; else -> NonEdge store */
s_and_b32 s64, 63, s[sgprSizeJ]                    // s64 = s[sgprSizeJ] % 64
s_add_u32 s65, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s65                // wg1 >= nwg1-1
s_cselect_b32 s64, s64, 0                          // set rem
s_cmpk_gt_u32 s64, 0                               // rem > 0
s_cbranch_scc1 label_GW_B0_FD0_VW4_MB_Then         // jump if edges required
label_GW_B0_FD0_VW4_MB_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=4 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4); (2,0,0,0:vw4); (3,0,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_lshl_u32 v15, v11, v8, 2                     // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=8, coord0Vgpr=8 (multiple bpe)

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0), (3, 0, 0, 0)] */
v_mov_b32 v[vgprValuC+-4], v[vgprValuC+0]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-3], v[vgprValuC+1]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-2], v[vgprValuC+2]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+-1], v[vgprValuC+3]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+16], v[vgprValuC+4]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+17], v[vgprValuC+5]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+18], v[vgprValuC+6]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+19], v[vgprValuC+7]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+20], v[vgprValuC+8]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+21], v[vgprValuC+9]          // Rearrange MI out reg
v_mov_b32 v[vgprValuC+22], v[vgprValuC+10]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+23], v[vgprValuC+11]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+24], v[vgprValuC+12]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+25], v[vgprValuC+13]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+26], v[vgprValuC+14]         // Rearrange MI out reg
v_mov_b32 v[vgprValuC+27], v[vgprValuC+15]         // Rearrange MI out reg

/* apply mask, calc new C and issue writes */
buffer_store_dwordx4 v[24:27], v15, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_mul_i32 s64, s[sgprStrideD1J], 64                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_store_dwordx4 v[44:47], v15, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_mul_i32 s64, s[sgprStrideD1J], 64                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_store_dwordx4 v[48:51], v15, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_mul_i32 s64, s[sgprStrideD1J], 64                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_store_dwordx4 v[52:55], v15, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End_3                            // jump to end
label_GW_B0_FD0_VW4_MB_NonEdgeEnd:
label_GW_B0_FD0_VW4_MB_Then:
// edge store (deferred)
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW4_Then_Deferred_3, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_1             // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_3
label_ThenDeferredDir_1:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_3
/* ============================================================ */
/*  Edge store B0 FD0 VW4 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW4_Then_Deferred_Return_3:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s15, label_GW_End_3, 4                   // target branch offset
s_cmp_ge_i32 s15, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_1       // jump when positive
s_abs_i32 s15, s15                                 // abs offset
s_sub_u32 s8, s8, s15                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_3
label_ThenDeferredReturnDir_1:
s_add_u32 s8, s8, s15                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_3
label_GW_B0_FD0_VW4_MB_Else:
label_GW_B0_FD0_VW1_MB_Else:
label_GW_B0_FD0_VW1_MB_Then:
// edge store (deferred)
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW1_Then_Deferred, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir               // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred
label_ThenDeferredDir:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred
/* ============================================================ */
/*  Edge store B0 FD0 VW1 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW1_Then_Deferred_Return:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s15, label_GW_End_3, 4                   // target branch offset
s_cmp_ge_i32 s15, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir         // jump when positive
s_abs_i32 s15, s15                                 // abs offset
s_sub_u32 s8, s8, s15                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_3
label_ThenDeferredReturnDir:
s_add_u32 s8, s8, s15                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_3
label_GW_End_3:
label_KernelEnd:
s_endpgm                                           // Kernel End
label_ASM_End:  /// The end of the kernel
