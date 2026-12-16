
/******************************************/
/* Begin Kernel                           */
/******************************************/
.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.protected Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGKPL1_MGPE1_MGP1_MGRW1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_1_WGMXCC1
.globl Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGKPL1_MGPE1_MGP1_MGRW1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_1_WGMXCC1
.p2align 8
.type Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGKPL1_MGPE1_MGP1_MGRW1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_1_WGMXCC1,@function
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGKPL1_MGPE1_MGP1_MGRW1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_1_WGMXCC1
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_accum_offset 256 // accvgpr offset
  .amdhsa_next_free_vgpr 260 // vgprs
  .amdhsa_next_free_sgpr 84 // sgprs
  .amdhsa_group_segment_fixed_size 69632 // lds bytes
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
/* Num AccVGPR=4 */
/* Num SGPR   =84 */

/******************************************/
/* Optimizations and Config:              */
/******************************************/
/* ThreadTile= 4 x 1 */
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
  - .name: Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGKPL1_MGPE1_MGP1_MGRW1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_1_WGMXCC1
    .symbol: 'Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGKPL1_MGPE1_MGP1_MGRW1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_1_WGMXCC1.kd'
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
      - .name:            activationAlpha
        .size:            4
        .offset:          176
        .value_kind:      by_value
        .value_type:      f32
      - .name:            activationBeta
        .size:            4
        .offset:          180
        .value_kind:      by_value
        .value_type:      f32
      - .name:            activationType
        .size:            4
        .offset:          184
        .value_kind:      by_value
        .value_type:      u32
      - .name:            batchOffsetD
        .size:            8
        .offset:          188
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetC
        .size:            8
        .offset:          196
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetA
        .size:            8
        .offset:          204
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetB
        .size:            8
        .offset:          212
        .value_kind:      by_value
        .value_type:      u64
    .group_segment_fixed_size:   69632
    .kernarg_segment_align:      8
    .kernarg_segment_size:       224
    .max_flat_workgroup_size:    64
    .private_segment_fixed_size: 0
    .sgpr_count:                 84
    .sgpr_spill_count:           0
    .vgpr_count:                 256
    .vgpr_spill_count:           0
    .wavefront_size:             64
...
.end_amdgpu_metadata
Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFHPS_MO40_MGRIPM3_MGCS1_MGKPL1_MGPE1_MGP1_MGRW1_MGSG1_NTn1_NTA4_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSN_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_1_WGMXCC1:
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
.set sgprScaleStartParityMXSB, 47
.set sgprScaleStartParityMXSA, 48
.set sgprSwapMXSB, 49
.set sgprSwapMXSA, 50
.set sgprSwapB, 51
.set sgprSwapA, 52
.set sgprLocalWriteBaseAddrMXSB, 53
.set sgprLocalWriteBaseAddrMXSA, 54
.set sgprLocalWriteBaseAddrB, 55
.set sgprLocalWriteBaseAddrA, 56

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

.set MT0, 16
.set MT1, 16
.set DepthU, 1024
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
.set LdsOneBlockSize, 33792
.set LdsBlockEndSize, 67584

/******************************************/
/* Allocate Resources                     */
/******************************************/
v_mov_b32 v60, 0

/* Load num of Gemms */
s_load_dword s57, s[sgprKernArgAddress:sgprKernArgAddress+1], 0

/* Load packed kernel args (StaggerU/GSU) */
s_load_dword s59, s[sgprKernArgAddress:sgprKernArgAddress+1], 4

/* Load WGM data */
s_load_dword s[sgprWGM], s[sgprKernArgAddress:sgprKernArgAddress+1], 8

/* Load num of WGs */
s_load_dword s60, s[sgprKernArgAddress:sgprKernArgAddress+1], 12
s_waitcnt lgkmcnt(0)                               // load args
s_lshr_b32 s58, s57, 0x1e                          // Get arg type
s_and_b32 s57, 0x3fffffff, s57                     // Get nums of gemm
s_cmp_eq_u32 s58, 3                                // Is kernel argType == 3
s_cbranch_scc1 label_Bypass_ArgType3_to_ArgType0_Instance1
s_cmp_eq_u32 s58, 0                                // Is kernel args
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

/* pad 32 snops to satisfy 0x100 code size for Preload Backward Compatibility Prologue */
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
v_mov_b32 v60, 0
s_cmp_eq_u32 s2, 1
s_cbranch_scc0 label_MxoptMt16EarlyGeneric
s_cmp_eq_u32 s3, 1
s_cbranch_scc0 label_MxoptMt16EarlyGeneric
s_cmp_eq_u32 s4, 1073807361
s_cbranch_scc0 label_MxoptMt16EarlyGeneric
s_cmp_eq_u32 s5, 224
s_cbranch_scc0 label_MxoptMt16EarlyGeneric
s_cmp_eq_u32 s6, 1792
s_cbranch_scc0 label_MxoptMt16EarlyGeneric
s_cmp_eq_u32 s7, 32
s_cbranch_scc0 label_MxoptMt16EarlyGeneric
s_cmp_eq_u32 s8, 1
s_cbranch_scc0 label_MxoptMt16EarlyGeneric
s_cmp_eq_u32 s9, 5120
s_cbranch_scc0 label_MxoptMt16EarlyGeneric
s_cmp_ge_u32 s13, 112
s_cselect_b32 s78, 112, 0
s_sub_u32 s77, s13, s78
s_mul_i32 s77, s77, 81920
s_add_u32 s60, s10, s77
s_addc_u32 s61, s11, 0
s_mov_b32 s62, 16384
s_mov_b32 s63, 131072
v_lshlrev_b32 v1, 4, v0
buffer_load_dwordx4 v[64:67], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[68:71], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[72:75], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[76:79], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
buffer_load_dwordx4 v[80:83], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[84:87], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[88:91], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[92:95], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
buffer_load_dwordx4 v[96:99], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[100:103], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[104:107], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[108:111], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
buffer_load_dwordx4 v[112:115], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[116:119], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[120:123], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[124:127], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
v_mov_b32 v60, 1
label_MxoptMt16EarlyGeneric:
s_and_b32 s57, 0x3fffffff, s2                      // Get nums of gemm
s_lshr_b32 s58, s2, 0x1e                           // Get arg type
s_mov_b32 s59, s3                                  // Preload internal args
s_cmp_eq_u32 s58, 3                                // Is kernel argType == 3
s_cbranch_scc1 label_Bypass_ArgType3_to_ArgType0_Instance2
s_cmp_eq_u32 s58, 0                                // Is kernel args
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
s_mov_b32 s60, s5                                  // Load num of WGs
label_common_kernel_entry:  /// for both preload/non-preload common code
s_mov_b32 s[sgprWorkGroup0+0], s13                 // restore workgroup id
s_mov_b32 s[sgprWorkGroup0+1], s14                 // restore workgroup id
s_mov_b32 s[sgprWorkGroup0+2], s15                 // restore workgroup id
s_and_b32 s[sgprStaggerU], s59, 0xffff0000         // Restore StaggerU related vars
s_lshr_b32 s[sgprStaggerU], s[sgprStaggerU], 0x10
s_and_b32 s[sgprGSU], s59, 0xffff                  // Restore GSUConfig and GSU
s_mov_b32 s[sgprArgType], s58
s_mov_b32 m0, 0x11000                              // LDS clamp at 69632 bytes
v_mov_b32 v[vgprSerial], v0                        // thread serial id
s_cmp_eq_u32 s58, 0
s_cbranch_scc0 label_MxoptMt16MapGeneric
s_cmp_eq_u32 s57, 1
s_cbranch_scc0 label_MxoptMt16MapGeneric
s_cmp_eq_u32 s59, 1
s_cbranch_scc0 label_MxoptMt16MapGeneric
s_cmp_eq_u32 s60, 224
s_cbranch_scc0 label_MxoptMt16MapGeneric
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s[sgprSizeI], 1792
s_cbranch_scc0 label_MxoptMt16MapGeneric
s_cmp_eq_u32 s[sgprSizeJ], 32
s_cbranch_scc0 label_MxoptMt16MapGeneric
s_cmp_eq_u32 s[sgprSizeK], 1
s_cbranch_scc0 label_MxoptMt16MapGeneric
s_cmp_eq_u32 s[sgprSizeL], 5120
s_cbranch_scc0 label_MxoptMt16MapGeneric
s_mov_b32 s[sgprWorkGroup1], 0
s_cmp_ge_u32 s13, 112
s_cselect_b32 s[sgprWorkGroup1], 1, 0
s_mul_i32 s58, s[sgprWorkGroup1], 112
s_sub_u32 s[sgprWorkGroup0], s13, s58
s_mov_b32 s[sgprWorkGroup2], 0
s_mov_b32 s[sgprNumWorkGroups0], 112
s_mov_b32 s[sgprNumWorkGroups1], 2
s_branch label_MultiGemmEnd
label_MxoptMt16MapGeneric:

/* remap workgroup to XCCs */
s_lshr_b32 s66, s[sgprWGM], 0x10                   // Get WGMXCC
s_ff1_i32_b32 s66, s66                             // Get log(WGMXCC)
s_lshr_b32 s67, s[sgprWGM], 0x16                   // Get CU_Count
/* remap WGs if WGMXCC > 1 ( log(WGMXCC) > 0 ) */
s_cmp_gt_i32 s66, 0
s_cbranch_scc0 label_skip_WGMXCC
/* only remap WGs in the range */
s_lshr_b32 s63, s60, s66
s_lshl_b32 s63, s63, s66
s_cmp_ge_u32 s[sgprWorkGroup0], s63
s_cbranch_scc1 label_skip_WGMXCC
s_cmp_eq_u32 s67, 0                                // CU_Count == 0 ?
s_cbranch_scc0 label_XCCG_nonzero
s_lshr_b32 s63, s[sgprWorkGroup0], s66
s_bfm_b32 s64, s66, 0
s_and_b32 s64, s[sgprWorkGroup0], s64
s_lshr_b32 s65, s60, s66
s_mul_i32 s64, s64, s65
s_add_u32 s[sgprWorkGroup0], s63, s64
s_branch label_skip_WGMXCC
label_XCCG_nonzero:
/* temp0 = (wg//CU_Count)*CU_Count */
v_cvt_f64_u32 v[2:3], s67                          // s63 = s[sgprWorkGroup0] / s67
v_rcp_f64 v[2:3], v[2:3]                           // s63 = s[sgprWorkGroup0] / s67
v_cvt_f64_u32 v[4:5], s[sgprWorkGroup0]            // s63 = s[sgprWorkGroup0] / s67
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s63 = s[sgprWorkGroup0] / s67
v_cvt_u32_f64 v2, v[2:3]                           // s63 = s[sgprWorkGroup0] / s67
v_mul_lo_u32 v3, v2, s67                           // s63 = s[sgprWorkGroup0] / s67
v_sub_u32 v4, s[sgprWorkGroup0], v3                // s63 = s[sgprWorkGroup0] / s67
v_cmpx_ge_u32 exec, v4, s67                        // s63 = s[sgprWorkGroup0] / s67
v_add_u32 v2, v2, 1                                // s63 = s[sgprWorkGroup0] / s67
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v3, v2, s67                           // s63 = s[sgprWorkGroup0] / s67
v_sub_u32 v4, s[sgprWorkGroup0], v3                // s63 = s[sgprWorkGroup0] / s67
v_readfirstlane_b32 s63, v2                        // quotient
v_readfirstlane_b32 s64, v4                        // remainder
s_mul_i32 s63, s63, s67
/* temp1 = (wg%CU_Count)//WGMXCC */
s_lshr_b32 s64, s64, s66
/* temp0 = temp0 + temp1 */
s_add_u32 s63, s63, s64
/* temp1 = (wg%WGMXCC) * ((WGs - (WGs//CU_Count) * CU_Count) if (wg > (WGs//CU_Count) * CU_Count) else CU_Count)//WGMXCC */
v_cvt_f64_u32 v[2:3], s67                          // s64 = s60 / s67
v_rcp_f64 v[2:3], v[2:3]                           // s64 = s60 / s67
v_cvt_f64_u32 v[4:5], s60                          // s64 = s60 / s67
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s64 = s60 / s67
v_cvt_u32_f64 v2, v[2:3]                           // s64 = s60 / s67
v_mul_lo_u32 v3, v2, s67                           // s64 = s60 / s67
v_sub_u32 v4, s60, v3                              // s64 = s60 / s67
v_cmpx_ge_u32 exec, v4, s67                        // s64 = s60 / s67
v_add_u32 v2, v2, 1                                // s64 = s60 / s67
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s64, v2                        // quotient
s_mul_i32 s64, s64, s67
s_sub_u32 s65, s60, s64
s_cmp_gt_u32 s[sgprWorkGroup0], s64
s_cselect_b32 s64, s65, s67
s_lshr_b32 s64, s64, s66
s_bfm_b32 s65, s66, 0
s_and_b32 s65, s[sgprWorkGroup0], s65
s_mul_i32 s64, s64, s65
/* WorkGroup0 = temp0 + temp1 */
s_add_u32 s[sgprWorkGroup0], s63, s64
label_skip_WGMXCC:  /// skip WGMXCC if no enough WGs to remap
s_cmp_eq_u32 s58, 3
s_cbranch_scc1 label_ArgType3_Routed_To_ArgType0
s_cmp_eq_u32 s58, 0
s_cbranch_scc0 label_MultiGemm
label_ArgType3_Routed_To_ArgType0:
s_lshr_b32 s[sgprNumWorkGroups0], s[sgprSizesFree+0], 4 // s[sgprNumWorkGroups0] = s[sgprSizesFree+0] / 16
s_and_b32 s59, 15, s[sgprSizesFree+0]              // s59 = s[sgprSizesFree+0] % 16
s_cmp_gt_u32 s59, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups0], s[sgprNumWorkGroups0], 0 // Increment if remainder > 0
s_lshr_b32 s[sgprNumWorkGroups1], s[sgprSizesFree+1], 4 // s[sgprNumWorkGroups1] = s[sgprSizesFree+1] / 16
s_and_b32 s59, 15, s[sgprSizesFree+1]              // s59 = s[sgprSizesFree+1] % 16
s_cmp_gt_u32 s59, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups1], s[sgprNumWorkGroups1], 0 // Increment if remainder > 0
s_waitcnt lgkmcnt(0)                               // wait for 92/0 bytes of kern args over preload

/* remap wg from 1D(idxWG012) to 3D(wg2,wg1,wg0) */
/* wg2 = idxWG012 * smallMagicNumber(1/(numWG0*numWG1)) */
s_mul_i32 s58, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1]
s_and_b32 s59, s[sgprGSU], 0xfff                   // Restore GSU
s_mul_i32 s58, s58, s59
v_cvt_f32_u32 v1, s58                              // s58 = s[sgprWorkGroup0] / s58
v_rcp_iflag_f32 v1, v1                             // s58 = s[sgprWorkGroup0] / s58
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s58 = s[sgprWorkGroup0] / s58
v_mul_lo_u32 v2, v1, s58                           // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprWorkGroup0], v1             // s58 = s[sgprWorkGroup0] / s58
v_mul_lo_u32 v2, v1, s58                           // s58 = s[sgprWorkGroup0] / s58
v_sub_u32 v2, s[sgprWorkGroup0], v2                // s58 = s[sgprWorkGroup0] / s58
v_cmpx_ge_u32 exec, v2, s58                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s58                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s58                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s58                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s58, v1                        // quotient
s_mov_b32 s[sgprWorkGroup2], s58
/* idxWG01 = idxWG012 - wg2 * numWG0 * numWG1 */
s_mul_i32 s58, s[sgprNumWorkGroups1], s[sgprNumWorkGroups0]
s_mul_i32 s58, s58, s[sgprWorkGroup2]
s_mul_i32 s58, s58, s59
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s58
/* wg1 = idxWG01 * smallMagicNumber(1/numWG0) */
v_cvt_f32_u32 v1, s[sgprNumWorkGroups0]            // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_rcp_iflag_f32 v1, v1                             // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups0]         // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprWorkGroup0], v1             // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups0]         // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_sub_u32 v2, s[sgprWorkGroup0], v2                // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s58, v1                        // quotient
s_mov_b32 s[sgprWorkGroup1], s58
/* wg0 = idxWG01 - wg1 * numWG0 */
s_mul_i32 s58, s[sgprWorkGroup1], s[sgprNumWorkGroups0]
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s58
s_branch label_MultiGemmEnd
label_MultiGemm:

/* Check if custom structure pointer is null */
s_and_b32 s66, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s66, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_IsExternalValid               // branch if ArgType == 2
s_mov_b32 s15, 172                                 // KernArgAddressOffset
s_mul_i32 s64, s57, 4
s_mov_b64 s[58:59], s[sgprKernArgAddress:sgprKernArgAddress+1]
s_branch label_IsExternalValidEnd
label_IsExternalValid:
s_mov_b32 s15, 260
s_mov_b32 s64, 0
s_mov_b64 s[58:59], s[sgprKernArgAddress:sgprKernArgAddress+1]
label_IsExternalValidEnd:
s_cmpk_eq_u32 s57, 1                               // if gemm_count is 1?
s_cbranch_scc1 label_GG_WaveSearch_OneGemm         // one gemm: the scalar path below

/* Grouped Gemm:: wave-parallel search, 64 gemms per chunk, 6 chunks per load */
s_waitcnt lgkmcnt(0)
v_and_b32 v28, 63, v[vgprSerial]                   // lane id
s_mov_b32 s14, 0                                   // first gemm of the load
s_mov_b32 s65, 0                                   // tiles before the chunk
label_GG_WaveSearch_Loop:
v_add_u32 v29, s14, v28                            // gemm index
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[60:61]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s64, v29                            // + offset of the first gemm
global_load_dwordx4 v[4:7], v29, s[58:59]          // chunk 0: load M, N, B, K
s_add_u32 s62, s14, 64
s_cmp_ge_u32 s62, s57                              // chunk 1 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 64, v29
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[60:61]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s64, v29                            // + offset of the first gemm
global_load_dwordx4 v[8:11], v29, s[58:59]         // chunk 1: load M, N, B, K
s_add_u32 s62, s14, 128
s_cmp_ge_u32 s62, s57                              // chunk 2 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 128, v29
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[60:61]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s64, v29                            // + offset of the first gemm
global_load_dwordx4 v[12:15], v29, s[58:59]        // chunk 2: load M, N, B, K
s_add_u32 s62, s14, 192
s_cmp_ge_u32 s62, s57                              // chunk 3 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 192, v29
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[60:61]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s64, v29                            // + offset of the first gemm
global_load_dwordx4 v[16:19], v29, s[58:59]        // chunk 3: load M, N, B, K
s_add_u32 s62, s14, 256
s_cmp_ge_u32 s62, s57                              // chunk 4 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 256, v29
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[60:61]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s64, v29                            // + offset of the first gemm
global_load_dwordx4 v[20:23], v29, s[58:59]        // chunk 4: load M, N, B, K
s_add_u32 s62, s14, 320
s_cmp_ge_u32 s62, s57                              // chunk 5 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 320, v29
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[60:61]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s15                         // gemm index * arg stride
v_add_u32 v29, s64, v29                            // + offset of the first gemm
global_load_dwordx4 v[24:27], v29, s[58:59]        // chunk 5: load M, N, B, K
label_GG_WaveSearch_LoadsDone:
s_waitcnt vmcnt(0)
/* chunk 0 */
v_add_u32 v29, s14, v28                            // gemm index
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v4
v_and_b32 v32, 15, v4
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 4, v5
v_and_b32 v29, 15, v5
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v6                          // * batch
s_and_b32 s62, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s62                         // * GSU
v_cndmask_b32 v30, 0, v30, s[60:61]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s65
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s65                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[60:61], 15, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[60:61], 31, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[60:61], 47, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[60:61], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s62, s60, s61
s_cbranch_scc1 label_GG_WaveSearch_Hit0
s_mov_b32 s65, s19
s_add_u32 s62, s14, 64
s_cmp_ge_u32 s62, s57                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last0
/* chunk 1 */
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 64, v29
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v8
v_and_b32 v32, 15, v8
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 4, v9
v_and_b32 v29, 15, v9
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v10                         // * batch
s_and_b32 s62, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s62                         // * GSU
v_cndmask_b32 v30, 0, v30, s[60:61]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s65
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s65                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[60:61], 15, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[60:61], 31, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[60:61], 47, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[60:61], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s62, s60, s61
s_cbranch_scc1 label_GG_WaveSearch_Hit1
s_mov_b32 s65, s19
s_add_u32 s62, s14, 128
s_cmp_ge_u32 s62, s57                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last1
/* chunk 2 */
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 128, v29
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v12
v_and_b32 v32, 15, v12
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 4, v13
v_and_b32 v29, 15, v13
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v14                         // * batch
s_and_b32 s62, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s62                         // * GSU
v_cndmask_b32 v30, 0, v30, s[60:61]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s65
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s65                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[60:61], 15, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[60:61], 31, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[60:61], 47, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[60:61], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s62, s60, s61
s_cbranch_scc1 label_GG_WaveSearch_Hit2
s_mov_b32 s65, s19
s_add_u32 s62, s14, 192
s_cmp_ge_u32 s62, s57                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last2
/* chunk 3 */
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 192, v29
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v16
v_and_b32 v32, 15, v16
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 4, v17
v_and_b32 v29, 15, v17
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v18                         // * batch
s_and_b32 s62, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s62                         // * GSU
v_cndmask_b32 v30, 0, v30, s[60:61]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s65
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s65                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[60:61], 15, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[60:61], 31, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[60:61], 47, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[60:61], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s62, s60, s61
s_cbranch_scc1 label_GG_WaveSearch_Hit3
s_mov_b32 s65, s19
s_add_u32 s62, s14, 256
s_cmp_ge_u32 s62, s57                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last3
/* chunk 4 */
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 256, v29
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v20
v_and_b32 v32, 15, v20
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 4, v21
v_and_b32 v29, 15, v21
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v22                         // * batch
s_and_b32 s62, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s62                         // * GSU
v_cndmask_b32 v30, 0, v30, s[60:61]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s65
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s65                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[60:61], 15, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[60:61], 31, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[60:61], 47, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[60:61], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s62, s60, s61
s_cbranch_scc1 label_GG_WaveSearch_Hit4
s_mov_b32 s65, s19
s_add_u32 s62, s14, 320
s_cmp_ge_u32 s62, s57                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last4
/* chunk 5 */
v_add_u32 v29, s14, v28                            // gemm index
v_add_u32 v29, 320, v29
v_cmp_gt_u32 s[60:61], s57, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v24
v_and_b32 v32, 15, v24
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 4, v25
v_and_b32 v29, 15, v25
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v26                         // * batch
s_and_b32 s62, s[sgprGSU], 0xfff                   // Restore GSU
v_mul_lo_u32 v30, v30, s62                         // * GSU
v_cndmask_b32 v30, 0, v30, s[60:61]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s65
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s65                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[60:61], 15, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[60:61], 31, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[60:61], 47, v28
v_cndmask_b32 v29, v29, v32, s[60:61]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[60:61], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s62, s60, s61
s_cbranch_scc1 label_GG_WaveSearch_Hit5
s_mov_b32 s65, s19
s_add_u32 s62, s14, 384
s_cmp_ge_u32 s62, s57                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last5
s_add_u32 s14, s14, 384
s_branch label_GG_WaveSearch_Loop
label_GG_WaveSearch_Last0:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit0:
s_ff1_i32_b32 s62, s61                             // ff1(cmp_hi)
s_add_u32 s62, s62, 32
s_ff1_i32_b32 s63, s60                             // ff1(cmp_lo)
s_cmp_eq_i32 s63, -1
s_cselect_b32 s63, s62, s63
label_GG_WaveSearch_Select0:
v_readlane_b32 s16, v4, s63
v_readlane_b32 s17, v5, s63
v_readlane_b32 s18, v6, s63
v_readlane_b32 s19, v7, s63
v_readlane_b32 s62, v30, s63                       // tiles of the gemm
v_readlane_b32 s65, v31, s63                       // inclusive tile prefix
s_add_u32 s14, s14, s63
s_add_u32 s14, s14, 1                              // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last1:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit1:
s_ff1_i32_b32 s62, s61                             // ff1(cmp_hi)
s_add_u32 s62, s62, 32
s_ff1_i32_b32 s63, s60                             // ff1(cmp_lo)
s_cmp_eq_i32 s63, -1
s_cselect_b32 s63, s62, s63
label_GG_WaveSearch_Select1:
v_readlane_b32 s16, v8, s63
v_readlane_b32 s17, v9, s63
v_readlane_b32 s18, v10, s63
v_readlane_b32 s19, v11, s63
v_readlane_b32 s62, v30, s63                       // tiles of the gemm
v_readlane_b32 s65, v31, s63                       // inclusive tile prefix
s_add_u32 s14, s14, s63
s_add_u32 s14, s14, 65                             // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last2:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit2:
s_ff1_i32_b32 s62, s61                             // ff1(cmp_hi)
s_add_u32 s62, s62, 32
s_ff1_i32_b32 s63, s60                             // ff1(cmp_lo)
s_cmp_eq_i32 s63, -1
s_cselect_b32 s63, s62, s63
label_GG_WaveSearch_Select2:
v_readlane_b32 s16, v12, s63
v_readlane_b32 s17, v13, s63
v_readlane_b32 s18, v14, s63
v_readlane_b32 s19, v15, s63
v_readlane_b32 s62, v30, s63                       // tiles of the gemm
v_readlane_b32 s65, v31, s63                       // inclusive tile prefix
s_add_u32 s14, s14, s63
s_add_u32 s14, s14, 129                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last3:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit3:
s_ff1_i32_b32 s62, s61                             // ff1(cmp_hi)
s_add_u32 s62, s62, 32
s_ff1_i32_b32 s63, s60                             // ff1(cmp_lo)
s_cmp_eq_i32 s63, -1
s_cselect_b32 s63, s62, s63
label_GG_WaveSearch_Select3:
v_readlane_b32 s16, v16, s63
v_readlane_b32 s17, v17, s63
v_readlane_b32 s18, v18, s63
v_readlane_b32 s19, v19, s63
v_readlane_b32 s62, v30, s63                       // tiles of the gemm
v_readlane_b32 s65, v31, s63                       // inclusive tile prefix
s_add_u32 s14, s14, s63
s_add_u32 s14, s14, 193                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last4:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit4:
s_ff1_i32_b32 s62, s61                             // ff1(cmp_hi)
s_add_u32 s62, s62, 32
s_ff1_i32_b32 s63, s60                             // ff1(cmp_lo)
s_cmp_eq_i32 s63, -1
s_cselect_b32 s63, s62, s63
label_GG_WaveSearch_Select4:
v_readlane_b32 s16, v20, s63
v_readlane_b32 s17, v21, s63
v_readlane_b32 s18, v22, s63
v_readlane_b32 s19, v23, s63
v_readlane_b32 s62, v30, s63                       // tiles of the gemm
v_readlane_b32 s65, v31, s63                       // inclusive tile prefix
s_add_u32 s14, s14, s63
s_add_u32 s14, s14, 257                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last5:
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_WaveSearch_Hit5:
s_ff1_i32_b32 s62, s61                             // ff1(cmp_hi)
s_add_u32 s62, s62, 32
s_ff1_i32_b32 s63, s60                             // ff1(cmp_lo)
s_cmp_eq_i32 s63, -1
s_cselect_b32 s63, s62, s63
label_GG_WaveSearch_Select5:
v_readlane_b32 s16, v24, s63
v_readlane_b32 s17, v25, s63
v_readlane_b32 s18, v26, s63
v_readlane_b32 s19, v27, s63
v_readlane_b32 s62, v30, s63                       // tiles of the gemm
v_readlane_b32 s65, v31, s63                       // inclusive tile prefix
s_add_u32 s14, s14, s63
s_add_u32 s14, s14, 321                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_OneGemm:

/* Grouped Gemm:: prefetch 1 arg load */
s_mov_b32 s14, 1
s_mov_b32 s65, 0
s_load_dwordx4 s[16:19], s[58:59], s64

/* Grouped Gemm:: noLoadLoop */
label_wgTable_noLoadLoop:
s_waitcnt lgkmcnt(0)
s_lshr_b32 s62, s16, 4                             // s62 = s16 / 16
s_and_b32 s60, 15, s16                             // s60 = s16 % 16
s_addc_u32 s62, s62, 0
s_lshr_b32 s63, s17, 4                             // s63 = s17 / 16
s_and_b32 s60, 15, s17                             // s60 = s17 % 16
s_addc_u32 s63, s63, 0
s_mul_i32 s62, s62, s63
s_mul_i32 s62, s62, s18
s_and_b32 s58, s[sgprGSU], 0xfff                   // Restore GSU
s_mul_i32 s62, s62, s58
s_add_u32 s65, s65, s62
s_cmp_lt_u32 s[sgprWorkGroup0], s65                // wg < tiles of every gemm?
s_cbranch_scc1 label_GG_HasTile
s_endpgm                                           // past the last tile of every gemm: no work
label_GG_HasTile:

/* Grouped Gemm:: gemmIndex found */
label_FOUND:
s_sub_u32 s59, s14, 1
s_sub_u32 s58, s65, s62
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s58
/* Check if custom structure pointer is null */
s_and_b32 s66, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s66, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalStruct            // branch if ArgType == 2

/* Grouped Gemm: offset argument address to gemm */
/* Grouped Gemm: offset address from wg_table_start to args_start */
s_lshl2_add_u32 s[sgprKernArgAddress], s57, s[sgprKernArgAddress]
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0
/* Grouped Gemm: offset address from args_start to gemm_start */
s_mul_i32 s59, s59, 172                            // KernArgAddressOffset
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], s59
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0

/* Load Kernel Args */
s_load_dwordx16 s[20:35], s[sgprKernArgAddress:sgprKernArgAddress+1], 16 // 16
s_load_dwordx8 s[36:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 80 // 80
s_load_dwordx2 s[44:45], s[sgprKernArgAddress:sgprKernArgAddress+1], 112 // 112
s_branch label_LoadExternalStructEnd
label_LoadExternalStruct:
/* Grouped Gemm: offset address from args_start to gemm_start */
s_mul_i32 s59, s59, 260
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], s59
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
s_lshr_b32 s[sgprNumWorkGroups0], s[sgprSizesFree+0], 4 // s[sgprNumWorkGroups0] = s[sgprSizesFree+0] / 16
s_and_b32 s59, 15, s[sgprSizesFree+0]              // s59 = s[sgprSizesFree+0] % 16
s_cmp_gt_u32 s59, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups0], s[sgprNumWorkGroups0], 0 // Increment if remainder > 0
s_lshr_b32 s[sgprNumWorkGroups1], s[sgprSizesFree+1], 4 // s[sgprNumWorkGroups1] = s[sgprSizesFree+1] / 16
s_and_b32 s59, 15, s[sgprSizesFree+1]              // s59 = s[sgprSizesFree+1] % 16
s_cmp_gt_u32 s59, 0                                // Check if remainder > 0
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
s_mul_i32 s58, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1]
s_and_b32 s59, s[sgprGSU], 0xfff                   // Restore GSU
s_mul_i32 s58, s58, s59
v_cvt_f32_u32 v1, s58                              // s58 = s[sgprWorkGroup0] / s58
v_rcp_iflag_f32 v1, v1                             // s58 = s[sgprWorkGroup0] / s58
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s58 = s[sgprWorkGroup0] / s58
v_mul_lo_u32 v2, v1, s58                           // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprWorkGroup0], v1             // s58 = s[sgprWorkGroup0] / s58
v_mul_lo_u32 v2, v1, s58                           // s58 = s[sgprWorkGroup0] / s58
v_sub_u32 v2, s[sgprWorkGroup0], v2                // s58 = s[sgprWorkGroup0] / s58
v_cmpx_ge_u32 exec, v2, s58                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s58                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s58                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s58                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s58, v1                        // quotient
s_mov_b32 s[sgprWorkGroup2], s58
/* idxWG01 = idxWG012 - wg2 * numWG0 * numWG1 */
s_mul_i32 s58, s[sgprNumWorkGroups1], s[sgprNumWorkGroups0]
s_mul_i32 s58, s58, s[sgprWorkGroup2]
s_mul_i32 s58, s58, s59
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s58
/* wg1 = idxWG01 * smallMagicNumber(1/numWG0) */
v_cvt_f32_u32 v1, s[sgprNumWorkGroups0]            // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_rcp_iflag_f32 v1, v1                             // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups0]         // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprWorkGroup0], v1             // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups0]         // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_sub_u32 v2, s[sgprWorkGroup0], v2                // s58 = s[sgprWorkGroup0] / s[sgprNumWorkGroups0]
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s58, v1                        // quotient
s_mov_b32 s[sgprWorkGroup1], s58
/* wg0 = idxWG01 - wg1 * numWG0 */
s_mul_i32 s58, s[sgprWorkGroup1], s[sgprNumWorkGroups0]
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s58

/* Early stop if wg exceed */
s_cmp_ge_u32 s[sgprWorkGroup2], s[sgprSizesFree+2]
s_cbranch_scc0 label_NoEarlyStop_wgExceed
label_EarlyStop_if_wg_exceed:
s_endpgm
label_NoEarlyStop_wgExceed:

label_MultiGemmEnd:
.set sgprSrdA, 60
.set sgprSrdB, 64
.set sgprSrdMXSA, 68
.set sgprSrdMXSB, 72
.set sgprGlobalReadIncsA, 57
.set sgprGlobalReadIncsMXSA, 58
.set sgprGlobalReadIncsB, 59
.set sgprGlobalReadIncsMXSB, 76

/* Short circuit condition if Alpha == 0, then sumDims=0 */
v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0                // s[Alpha] == 0.0f ?
s_cbranch_vccz label_AlphaNonZero                  // branch if s[Alpha] != 0
s_mov_b32 s[sgprSizesSum+0], 0                     // Set summation dim=0 if Alpha == 0
label_AlphaNonZero:
s_cmp_eq_u32 s[sgprSizeL], 5120
s_cbranch_scc0 label_MxoptMt16TrimGeneric
s_cmp_eq_u32 s[sgprGSU], 1
s_cbranch_scc0 label_MxoptMt16TrimGeneric
s_cmp_eq_u32 s[sgprWGM], 1073807361
s_cbranch_scc0 label_MxoptMt16TrimGeneric
s_mov_b32 s[sgprScaleGroupSpanMXSA], 5120
s_mov_b32 s[sgprScaleGroupSpanMXSB], 5120
s_mov_b64 s[6:7], 0
s_mov_b32 s8, 1
s_mov_b32 s9, 1
s_branch label_WGM
label_MxoptMt16TrimGeneric:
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
s_and_b32 s57, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s57, 1                                // GSU == 1 ?
s_cbranch_scc1 label_GSU                           // branch if GSU == 1
// GSU-not-WGMapRR :nwg1 = (size1J + MT1J - 1) / MT1J;
s_and_b32 s57, s[sgprGSU], 0x4000                  // SCC = (GSUWGMRR == 1) ?
s_cbranch_scc1 label_GSUWGMRR                      // branch if GSUWGMRR == 1
s_and_b32 s57, s[sgprGSU], 0xfff                   // Restore GSU
v_cvt_f32_u32 v1, s57                              // s[sgprWorkGroup1] = s[sgprWorkGroup1] / s57
v_rcp_iflag_f32 v1, v1                             // s[sgprWorkGroup1] = s[sgprWorkGroup1] / s57
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // s[sgprWorkGroup1] = s[sgprWorkGroup1] / s57
v_mul_lo_u32 v2, v1, s57                           // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprWorkGroup1], v1             // s[sgprWorkGroup1] = s[sgprWorkGroup1] / s57
v_mul_lo_u32 v2, v1, s57                           // s[sgprWorkGroup1] = s[sgprWorkGroup1] / s57
v_sub_u32 v2, s[sgprWorkGroup1], v2                // s[sgprGSUSumIdx] = s[sgprWorkGroup1] % s57
v_cmpx_ge_u32 exec, v2, s57                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s57                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s57                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s57                              // remainder - divisor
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
s_mov_b32 s57, s[sgprWGM]                          // Restore WGM
s_sext_i32_i16 s57, s57                            // Restore WGM
s_cmp_gt_i32 s57, 1                                // WGM > 1 ?
s_cbranch_scc1 label_WGMPositive                   // branch if WGM > 1
s_cmp_ge_i32 s57, 0                                // WGM >= 0 ?
s_cbranch_scc1 label_WGM                           // branch if WGM >= 0
s_abs_i32 s57, s57                                 // abs(WGM)
v_cvt_f64_u32 v[2:3], s57                          // s60 = s[sgprWorkGroup0] / s57
v_rcp_f64 v[2:3], v[2:3]                           // s60 = s[sgprWorkGroup0] / s57
v_cvt_f64_u32 v[4:5], s[sgprWorkGroup0]            // s60 = s[sgprWorkGroup0] / s57
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s60 = s[sgprWorkGroup0] / s57
v_cvt_u32_f64 v2, v[2:3]                           // s60 = s[sgprWorkGroup0] / s57
v_mul_lo_u32 v3, v2, s57                           // s60 = s[sgprWorkGroup0] / s57
v_sub_u32 v4, s[sgprWorkGroup0], v3                // s60 = s[sgprWorkGroup0] / s57
v_cmpx_ge_u32 exec, v4, s57                        // s60 = s[sgprWorkGroup0] / s57
v_add_u32 v2, v2, 1                                // s60 = s[sgprWorkGroup0] / s57
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s60, v2                        // quotient
s_mul_i32 s61, s60, s57                            // quotient * non-magic divisor
s_sub_u32 s61, s[sgprWorkGroup0], s61              // WorkGroup0=remainder
s_mul_i32 s61, s61, s[sgprNumWorkGroups1]          // (wg1 % WGM)*NumWorkGroups1
s_add_u32 s61, s61, s[sgprWorkGroup1]              // wgSerial = wg0 + (wg1 % WGM)*NumWorkGroups1
v_cvt_f64_u32 v[2:3], s57                          // s58 = s[sgprNumWorkGroups0] / s57
v_rcp_f64 v[2:3], v[2:3]                           // s58 = s[sgprNumWorkGroups0] / s57
v_cvt_f64_u32 v[4:5], s[sgprNumWorkGroups0]        // s58 = s[sgprNumWorkGroups0] / s57
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s58 = s[sgprNumWorkGroups0] / s57
v_cvt_u32_f64 v2, v[2:3]                           // s58 = s[sgprNumWorkGroups0] / s57
v_mul_lo_u32 v3, v2, s57                           // s58 = s[sgprNumWorkGroups0] / s57
v_sub_u32 v4, s[sgprNumWorkGroups0], v3            // s58 = s[sgprNumWorkGroups0] / s57
v_cmpx_ge_u32 exec, v4, s57                        // s58 = s[sgprNumWorkGroups0] / s57
v_add_u32 v2, v2, 1                                // s58 = s[sgprNumWorkGroups0] / s57
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s58, v2                        // quotient
s_mul_i32 s59, s57, s58                            // quotient * non-magic divisor
s_sub_u32 s59, s[sgprNumWorkGroups0], s59          // NumWorkGroups0=remainder
s_cmp_eq_u32 s59, 0                                // remainder == 0 ?
s_cmov_b32 s59, s57                                // remainder = WGM if remainder == 0
s_cmp_ge_u32 s60, s58                              // blockId >= numFullBlocks ?
s_cselect_b32 s58, s59, s57
v_cvt_f64_u32 v[2:3], s58                          // s[sgprWorkGroup1] = s61 / s58
v_rcp_f64 v[2:3], v[2:3]                           // s[sgprWorkGroup1] = s61 / s58
v_cvt_f64_u32 v[4:5], s61                          // s[sgprWorkGroup1] = s61 / s58
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s[sgprWorkGroup1] = s61 / s58
v_cvt_u32_f64 v2, v[2:3]                           // s[sgprWorkGroup1] = s61 / s58
v_mul_lo_u32 v3, v2, s58                           // s[sgprWorkGroup1] = s61 / s58
v_sub_u32 v4, s61, v3                              // s[sgprWorkGroup1] = s61 / s58
v_cmpx_ge_u32 exec, v4, s58                        // s[sgprWorkGroup1] = s61 / s58
v_add_u32 v2, v2, 1                                // s[sgprWorkGroup1] = s61 / s58
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v3, v2, s58                           // s[sgprWorkGroup1] = s61 / s58
v_sub_u32 v4, s61, v3                              // s[sgprWorkGroup1] = s61 / s58
v_readfirstlane_b32 s[sgprWorkGroup1], v2          // quotient
v_readfirstlane_b32 s[sgprWorkGroup0], v4          // remainder
s_mul_i32 s[sgprWorkGroup0], s[sgprWorkGroup1], s58 // quotient * non-magic divisor
s_sub_u32 s[sgprWorkGroup0], s61, s[sgprWorkGroup0] // WorkGroup0=remainder
s_mul_i32 s60, s60, s57                            // blockId * WGM
s_add_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s60 // wg1 += blockId * WGM
s_branch label_WGM
label_WGMPositive:
s_mov_b32 s57, s57                                 // WGM
v_cvt_f64_u32 v[2:3], s57                          // s60 = s[sgprWorkGroup1] / s57
v_rcp_f64 v[2:3], v[2:3]                           // s60 = s[sgprWorkGroup1] / s57
v_cvt_f64_u32 v[4:5], s[sgprWorkGroup1]            // s60 = s[sgprWorkGroup1] / s57
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s60 = s[sgprWorkGroup1] / s57
v_cvt_u32_f64 v2, v[2:3]                           // s60 = s[sgprWorkGroup1] / s57
v_mul_lo_u32 v3, v2, s57                           // s60 = s[sgprWorkGroup1] / s57
v_sub_u32 v4, s[sgprWorkGroup1], v3                // s60 = s[sgprWorkGroup1] / s57
v_cmpx_ge_u32 exec, v4, s57                        // s60 = s[sgprWorkGroup1] / s57
v_add_u32 v2, v2, 1                                // s60 = s[sgprWorkGroup1] / s57
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s60, v2                        // quotient
s_mul_i32 s61, s60, s57                            // quotient * non-magic divisor
s_sub_u32 s61, s[sgprWorkGroup1], s61              // WorkGroup1=remainder
s_mul_i32 s61, s61, s[sgprNumWorkGroups0]          // (wg1 % WGM)*NumWorkGroups0
s_add_u32 s61, s61, s[sgprWorkGroup0]              // wgSerial = wg0 + (wg1 % WGM)*NumWorkGroups0
v_cvt_f64_u32 v[2:3], s57                          // s58 = s[sgprNumWorkGroups1] / s57
v_rcp_f64 v[2:3], v[2:3]                           // s58 = s[sgprNumWorkGroups1] / s57
v_cvt_f64_u32 v[4:5], s[sgprNumWorkGroups1]        // s58 = s[sgprNumWorkGroups1] / s57
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s58 = s[sgprNumWorkGroups1] / s57
v_cvt_u32_f64 v2, v[2:3]                           // s58 = s[sgprNumWorkGroups1] / s57
v_mul_lo_u32 v3, v2, s57                           // s58 = s[sgprNumWorkGroups1] / s57
v_sub_u32 v4, s[sgprNumWorkGroups1], v3            // s58 = s[sgprNumWorkGroups1] / s57
v_cmpx_ge_u32 exec, v4, s57                        // s58 = s[sgprNumWorkGroups1] / s57
v_add_u32 v2, v2, 1                                // s58 = s[sgprNumWorkGroups1] / s57
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s58, v2                        // quotient
s_mul_i32 s59, s57, s58                            // quotient * non-magic divisor
s_sub_u32 s59, s[sgprNumWorkGroups1], s59          // NumWorkGroups1=remainder
s_cmp_eq_u32 s59, 0                                // remainder == 0 ?
s_cmov_b32 s59, s57                                // remainder = WGM if remainder == 0
s_cmp_ge_u32 s60, s58                              // blockId >= numFullBlocks ?
s_cselect_b32 s58, s59, s57
v_cvt_f64_u32 v[2:3], s58                          // s[sgprWorkGroup0] = s61 / s58
v_rcp_f64 v[2:3], v[2:3]                           // s[sgprWorkGroup0] = s61 / s58
v_cvt_f64_u32 v[4:5], s61                          // s[sgprWorkGroup0] = s61 / s58
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s[sgprWorkGroup0] = s61 / s58
v_cvt_u32_f64 v2, v[2:3]                           // s[sgprWorkGroup0] = s61 / s58
v_mul_lo_u32 v3, v2, s58                           // s[sgprWorkGroup0] = s61 / s58
v_sub_u32 v4, s61, v3                              // s[sgprWorkGroup0] = s61 / s58
v_cmpx_ge_u32 exec, v4, s58                        // s[sgprWorkGroup0] = s61 / s58
v_add_u32 v2, v2, 1                                // s[sgprWorkGroup0] = s61 / s58
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v3, v2, s58                           // s[sgprWorkGroup0] = s61 / s58
v_sub_u32 v4, s61, v3                              // s[sgprWorkGroup0] = s61 / s58
v_readfirstlane_b32 s[sgprWorkGroup0], v2          // quotient
v_readfirstlane_b32 s[sgprWorkGroup1], v4          // remainder
s_mul_i32 s[sgprWorkGroup1], s[sgprWorkGroup0], s58 // quotient * non-magic divisor
s_sub_u32 s[sgprWorkGroup1], s61, s[sgprWorkGroup1] // WorkGroup1=remainder
s_mul_i32 s60, s60, s57                            // blockId * WGM
s_add_u32 s[sgprWorkGroup1], s[sgprWorkGroup1], s60 // wg1 += blockId * WGM
label_WGM:
s_cmp_eq_u32 s5, 0
s_cbranch_scc0 label_MT16_SetupGeneric
s_cmp_eq_u32 s46, 1
s_cbranch_scc0 label_MT16_SetupGeneric
s_cmp_eq_u32 s19, 5120
s_cbranch_scc0 label_MT16_SetupGeneric
s_cmp_eq_u32 s28, 5120
s_cbranch_scc0 label_MT16_SetupGeneric
s_cmp_eq_u32 s32, 5120
s_cbranch_scc0 label_MT16_SetupGeneric
s_and_b32 s77, s16, 15
s_cmp_eq_u32 s77, 0
s_cbranch_scc0 label_MT16_SetupGeneric
s_cmp_eq_u32 s17, 32
s_cbranch_scc0 label_MT16_SetupGeneric
s_mov_b32 s56, 0
s_mov_b32 s55, 16384
s_mov_b32 s54, 32768
s_mov_b32 s53, 33792
s_mov_b32 s52, 34816
s_mov_b32 s51, 34816
s_mov_b32 s50, 100352
s_mov_b32 s49, 100352
s_and_b32 s48, s2, 1
s_and_b32 s47, s3, 1
s_mul_i32 s77, s2, 81920
s_add_u32 s60, s20, s77
s_addc_u32 s61, s21, 0
s_mov_b32 s62, 77824
s_mov_b32 s63, 131072
s_mul_i32 s77, s3, 81920
s_add_u32 s64, s24, s77
s_addc_u32 s65, s25, 0
s_mov_b32 s66, 77824
s_mov_b32 s67, 131072
s_lshr_b32 s77, s2, 1
s_mul_i32 s77, s77, 5120
s_add_u32 s68, s22, s77
s_addc_u32 s69, s23, 0
s_mov_b32 s70, 1024
s_mov_b32 s71, 131072
s_mov_b64 s[72:73], s[26:27]
s_mov_b32 s74, 1024
s_mov_b32 s75, 131072
v_lshrrev_b32 v23, 3, v0
v_and_b32 v21, 7, v0
v_bfe_u32 v24, v0, 4, 1
v_lshlrev_b32 v24, 2, v24
v_xor_b32 v21, v21, v24
v_lshlrev_b32 v24, 4, v21
s_mov_b32 s77, 5120
v_mul_lo_u32 v25, s77, v23
v_add_u32 v1, v24, v25
v_and_b32 v24, 4, v21
v_add_u32 v21, 2, v21
v_and_b32 v21, 3, v21
v_or_b32 v21, v21, v24
v_lshlrev_b32 v21, 4, v21
v_add_u32 v25, 40960, v25
v_add_u32 v2, v21, v25
v_mov_b32 v7, v1
v_mov_b32 v8, v2
v_and_b32 v21, 15, v0
v_lshrrev_b32 v22, 4, v0
v_lshrrev_b32 v23, 3, v21
v_lshlrev_b32 v23, 1, v23
v_add_u32 v25, v22, v23
v_and_b32 v25, 3, v25
v_lshrrev_b32 v23, 1, v21
v_and_b32 v23, 1, v23
v_lshlrev_b32 v23, 2, v23
v_or_b32 v25, v25, v23
v_lshlrev_b32 v24, 7, v21
v_lshlrev_b32 v3, 4, v25
v_add_u32 v3, v3, v24
v_xor_b32 v5, 64, v3
v_add_u32 v9, 16384, v3
v_add_u32 v11, 16384, v5
s_mov_b32 s77, 34816
v_add_u32 v4, v3, s77
v_xor_b32 v4, v3, v4
v_add_u32 v6, v5, s77
v_xor_b32 v6, v5, v6
v_add_u32 v10, v9, s77
v_xor_b32 v10, v9, v10
v_add_u32 v12, v11, s77
v_xor_b32 v12, v11, v12
v_lshlrev_b32 v13, 4, v0
v_mov_b32 v17, v13
v_lshlrev_b32 v21, 2, v0
v_add_u32 v15, 32768, v21
v_add_u32 v19, 33792, v21
v_mov_b32 v14, s48
s_mov_b32 s78, 50397953
v_mul_lo_u32 v14, s78, v14
v_add_u32 v14, 50462976, v14
v_mov_b32 v18, s47
v_mul_lo_u32 v18, s78, v18
v_add_u32 v18, 50462976, v18
v_add_u32 v16, v15, s77
v_xor_b32 v16, v15, v16
v_add_u32 v20, v19, s77
v_xor_b32 v20, v19, v20
s_mov_b32 s12, 5
s_branch label_GSU_1
label_MT16_SetupGeneric:

/******************************************/
/* End setupNewTile                       */
/******************************************/
/* Compute shared offsets used by m0 in DTL loads */
v_lshrrev_b32 v1, 0x6, v[vgprSerial]               // Wave Id
s_mov_b32 s77, 16                                  // A: row offset
v_mov_b32 v4, 0                                    // A: one wave per partition
v_mov_b32 v5, v1                                   // A: partition = waveId
v_lshlrev_b32 v4, 0x3, v4                          // A: local row offset
v_mul_lo_u32 v5, s77, v5                           // A: wave row offset
v_add_u32 v2, v4, v5                               // A: row offset
s_mov_b32 s77, 16                                  // B: row offset
v_mov_b32 v4, 0                                    // B: one wave per partition
v_mov_b32 v5, v1                                   // B: partition = waveId
v_lshlrev_b32 v4, 0x3, v4                          // B: local row offset
v_mul_lo_u32 v5, s77, v5                           // B: wave row offset
v_add_u32 v3, v4, v5                               // B: row offset
v_lshlrev_b32 v2, 0x7, v2                          // Apply wave-specific offset for A
v_lshlrev_b32 v3, 0x7, v3                          // Apply wave-specific offset for B
s_nop 0                                            // Wait for VGPR to be ready
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrA], v2 // Store base LDS offset, will be modified
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrB], v3 // Store base LDS offset, will be modified
s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 0x4000
s_add_u32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], 34816
s_xor_b32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSwapB], s[sgprLocalWriteBaseAddrB], 34816
s_xor_b32 s[sgprSwapB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Compute shared offsets used by m0 in DTL loads */
v_lshrrev_b32 v1, 0x6, v[vgprSerial]               // Wave Id
v_lshlrev_b32 v1, 0xa, v1                          // Apply wave-specific common offset (1024) for A/B
s_nop 0                                            // Wait for VGPR to be ready
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrMXSA], v1 // Store base LDS offset, will be modified
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrMXSB], v1 // Store base LDS offset, will be modified
s_add_u32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], 0x8000
s_add_u32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], 0x8400
s_add_u32 s[sgprSwapMXSA], s[sgprLocalWriteBaseAddrMXSA], 34816
s_xor_b32 s[sgprSwapMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
s_add_u32 s[sgprSwapMXSB], s[sgprLocalWriteBaseAddrMXSB], 34816
s_xor_b32 s[sgprSwapMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]

/* global read addresses: addresses a */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s81, s[sgprWorkGroup0], 16            // WorkGroup[01] * roundup(MT/1)
s_mul_i32 s80, s[sgprWorkGroup0], 16               // WorkGroup[01] * roundup(MT/1)
s_sub_u32 s78, s[sgprSizeI], s80                   // numToEnd = size - WG*MT
s_min_u32 s78, s78, 16                             // min (numBlkToEnd, roundup(MT/1))
s_sub_u32 s78, s78, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s79, s78, s[sgprStrideA0I]            // numLine * stride
s_mul_i32 s78, s78, s[sgprStrideA0I]               // numLine * stride
s_add_u32 s78, s78, 1024                           // + DepthU (one K step)
s_lshl_b32 s[sgprSrdA+2], s78, 0                   // buffer_load limit for A (tile-boundary, avoids 32-bit overflow) (multiple bpe)
s_mul_hi_u32 s81, s80, s[sgprStrideA0I]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s80, s80, s[sgprStrideA0I]               // tlu=0, scaled tile-offset by stride
s_and_b32 s78, s[sgprGSU], 0x8000                  // SCC = (GSUC == 1) ?
s_cbranch_scc1 label_GSUC_A                        // branch if GSUC == 1
s_mul_hi_u32 s79, 1024, s[sgprGSUSumIdx]           // gsuOffset = DepthU*GSUSumIdx
s_mul_i32 s78, 1024, s[sgprGSUSumIdx]              // gsuOffset = DepthU*GSUSumIdx
s_branch label_GSUC_A_End
label_GSUC_A:
s_lshr_b32 s[sgprLoopCounterL], s[sgprSizesSum], 10 // s[LoopCounterL] = s[sgprSizesSum] / 1024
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
s_mul_i32 s79, s[sgprLoopCounterL], s[sgprGSUSumIdx] // quotient*GSUSumIdx
s_add_u32 s78, 1, s[sgprLoopCounterL]              // quotient+1
s_add_u32 s79, s79, s[sgprGSUSumIdx+1]             // quotient*GSUSumIdx+remainder
s_mul_i32 s78, s78, s[sgprGSUSumIdx]               // (quotient+1)*GSUSumIdx
s_cmp_lt_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx < numIterPerWgRemainder
s_cselect_b32 s78, s78, s79                        // (quotient+1)*GSUSumIdx if needed
s_mul_hi_u32 s79, s78, 1024                        // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
s_mul_i32 s78, s78, 1024                           // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
label_GSUC_A_End:
s_add_u32 s80, s80, s78                            // accum GsuOffset term to tilestart
s_addc_u32 s81, s81, s79                           // accum GsuOffset term to tilestart
s_and_b32 s77, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s77, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadA
s_mul_i32 s78, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadA_End
s_add_u32 s78, s78, s[sgprAddressA+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s79, s[sgprAddressA+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdA:sgprSrdA+1], s[78:79], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[78:79], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xbc // Load batchOffsetA from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdA+0], s[sgprSrdA+0], s78        // Add batch offset to A address (low)
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], s79       // Add batch offset to A address (high)
s_sub_u32 s[sgprSrdA+0], s[sgprSrdA+0], 0          // pre-pad to make room for possible pointer shift
s_subb_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // pre-pad to make room for possible pointer shift
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdA+0], s80, s[sgprSrdA+0]        // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdA+1], s81, s[sgprSrdA+1]       // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadA_End
label_StridedBatchedGemmLoadA:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s79, s[sgprStrideAK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s78, s[sgprStrideAK], s[sgprWorkGroup2]  // Stride*WG
s_add_u32 s80, s80, s78                            // accum wg term to tilestart
s_addc_u32 s81, s81, s79                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdA+0], s[sgprAddressA+0], s80    // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdA+1], s[sgprAddressA+1], s81   // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadA_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdA+3], Srd127_96                 // Set bits 127_96 in SRD

/* global read addresses: addresses mxsa */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s81, s[sgprWorkGroup0], 16            // WorkGroup[01] * MT
s_mul_i32 s80, s[sgprWorkGroup0], 16               // WorkGroup[01] * MT
s_lshr_b32 s80, s80, 5                             // floor(WG*MT / 32) -> swizzle-group units
s_add_u32 s78, s[sgprSizeI], 31                    // size + 32 - 1
s_lshr_b32 s78, s78, 5                             // roundup(size/32)
s_sub_u32 s78, s78, s80                            // numBlkToEnd = roundUp(size/32) - tileStart_blk
s_min_u32 s78, s78, 1                              // min (numBlkToEnd, roundup(MT/32))
s_sub_u32 s78, s78, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s79, s78, s[sgprStrideMXSA0I]         // numLine * stride
s_mul_i32 s78, s78, s[sgprStrideMXSA0I]            // numLine * stride
s_add_u32 s[sgprSrdMXSA+2], s78, s[sgprStrideMXSA0I] // compact full-panel buffer_load limit
s_mul_hi_u32 s81, s80, s[sgprStrideMXSA0I]         // tlu=0, scaled tile-offset by stride
s_mul_i32 s80, s80, s[sgprStrideMXSA0I]            // tlu=0, scaled tile-offset by stride
s_and_b32 s[sgprScaleStartParityMXSA], s[sgprWorkGroup0], 1 // MXSA: workgroup starts in the 2nd half of a swizzle group? (LR parity)
s_and_b32 s78, s[sgprGSU], 0x8000                  // SCC = (GSUC == 1) ?
s_cbranch_scc1 label_GSUC_MXSA                     // branch if GSUC == 1
s_mul_hi_u32 s79, 32, s[sgprGSUSumIdx]             // gsuOffset = DepthU*GSUSumIdx
s_mul_i32 s78, 32, s[sgprGSUSumIdx]                // gsuOffset = DepthU*GSUSumIdx
s_branch label_GSUC_MXSA_End
label_GSUC_MXSA:
s_lshr_b32 s[sgprLoopCounterL], s[sgprSizesSum], 10 // s[LoopCounterL] = s[sgprSizesSum] / 1024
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
s_mul_i32 s79, s[sgprLoopCounterL], s[sgprGSUSumIdx] // quotient*GSUSumIdx
s_add_u32 s78, 1, s[sgprLoopCounterL]              // quotient+1
s_add_u32 s79, s79, s[sgprGSUSumIdx+1]             // quotient*GSUSumIdx+remainder
s_mul_i32 s78, s78, s[sgprGSUSumIdx]               // (quotient+1)*GSUSumIdx
s_cmp_lt_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx < numIterPerWgRemainder
s_cselect_b32 s78, s78, s79                        // (quotient+1)*GSUSumIdx if needed
s_mul_hi_u32 s79, s78, 32                          // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
s_mul_i32 s78, s78, 32                             // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
label_GSUC_MXSA_End:
s_add_u32 s80, s80, s78                            // accum GsuOffset term to tilestart
s_addc_u32 s81, s81, s79                           // accum GsuOffset term to tilestart
s_and_b32 s77, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s77, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadMXSA
s_mul_i32 s78, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadMXSA_End
s_add_u32 s78, s78, s[sgprAddressMXSA+0]           // Offsetting to the location [Lower half of address]
s_addc_u32 s79, s[sgprAddressMXSA+1], 0            // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdMXSA:sgprSrdMXSA+1], s[78:79], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[78:79], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xc4 // Load batchOffsetMXSA from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdMXSA+0], s[sgprSrdMXSA+0], s78  // Add batch offset to MXSA address (low)
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], s79 // Add batch offset to MXSA address (high)
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSA+0], s80, s[sgprSrdMXSA+0]  // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSA+1], s81, s[sgprSrdMXSA+1] // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadMXSA_End
label_StridedBatchedGemmLoadMXSA:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s79, s[sgprStrideMXSAK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s78, s[sgprStrideMXSAK], s[sgprWorkGroup2] // Stride*WG
s_add_u32 s80, s80, s78                            // accum wg term to tilestart
s_addc_u32 s81, s81, s79                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSA+0], s[sgprAddressMXSA+0], s80 // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSA+1], s[sgprAddressMXSA+1], s81 // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadMXSA_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdMXSA+3], Srd127_96              // Set bits 127_96 in SRD

/* global read addresses: addresses b */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s81, s[sgprWorkGroup1], 16            // WorkGroup[01] * roundup(MT/1)
s_mul_i32 s80, s[sgprWorkGroup1], 16               // WorkGroup[01] * roundup(MT/1)
s_sub_u32 s78, s[sgprSizeJ], s80                   // numToEnd = size - WG*MT
s_min_u32 s78, s78, 16                             // min (numBlkToEnd, roundup(MT/1))
s_sub_u32 s78, s78, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s79, s78, s[sgprStrideB1J]            // numLine * stride
s_mul_i32 s78, s78, s[sgprStrideB1J]               // numLine * stride
s_add_u32 s78, s78, 1024                           // + DepthU (one K step)
s_lshl_b32 s[sgprSrdB+2], s78, 0                   // buffer_load limit for B (tile-boundary, avoids 32-bit overflow) (multiple bpe)
s_mul_hi_u32 s81, s80, s[sgprStrideB1J]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s80, s80, s[sgprStrideB1J]               // tlu=0, scaled tile-offset by stride
s_and_b32 s78, s[sgprGSU], 0x8000                  // SCC = (GSUC == 1) ?
s_cbranch_scc1 label_GSUC_B                        // branch if GSUC == 1
s_mul_hi_u32 s79, 1024, s[sgprGSUSumIdx]           // gsuOffset = DepthU*GSUSumIdx
s_mul_i32 s78, 1024, s[sgprGSUSumIdx]              // gsuOffset = DepthU*GSUSumIdx
s_branch label_GSUC_B_End
label_GSUC_B:
s_lshr_b32 s[sgprLoopCounterL], s[sgprSizesSum], 10 // s[LoopCounterL] = s[sgprSizesSum] / 1024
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
s_mul_i32 s79, s[sgprLoopCounterL], s[sgprGSUSumIdx] // quotient*GSUSumIdx
s_add_u32 s78, 1, s[sgprLoopCounterL]              // quotient+1
s_add_u32 s79, s79, s[sgprGSUSumIdx+1]             // quotient*GSUSumIdx+remainder
s_mul_i32 s78, s78, s[sgprGSUSumIdx]               // (quotient+1)*GSUSumIdx
s_cmp_lt_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx < numIterPerWgRemainder
s_cselect_b32 s78, s78, s79                        // (quotient+1)*GSUSumIdx if needed
s_mul_hi_u32 s79, s78, 1024                        // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
s_mul_i32 s78, s78, 1024                           // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
label_GSUC_B_End:
s_add_u32 s80, s80, s78                            // accum GsuOffset term to tilestart
s_addc_u32 s81, s81, s79                           // accum GsuOffset term to tilestart
s_and_b32 s77, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s77, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadB
s_mul_i32 s78, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadB_End
s_add_u32 s78, s78, s[sgprAddressB+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s79, s[sgprAddressB+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdB:sgprSrdB+1], s[78:79], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[78:79], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xc4 // Load batchOffsetB from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdB+0], s[sgprSrdB+0], s78        // Add batch offset to B address (low)
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], s79       // Add batch offset to B address (high)
s_sub_u32 s[sgprSrdB+0], s[sgprSrdB+0], 0          // pre-pad to make room for possible pointer shift
s_subb_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // pre-pad to make room for possible pointer shift
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdB+0], s80, s[sgprSrdB+0]        // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdB+1], s81, s[sgprSrdB+1]       // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadB_End
label_StridedBatchedGemmLoadB:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s79, s[sgprStrideBK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s78, s[sgprStrideBK], s[sgprWorkGroup2]  // Stride*WG
s_add_u32 s80, s80, s78                            // accum wg term to tilestart
s_addc_u32 s81, s81, s79                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdB+0], s[sgprAddressB+0], s80    // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdB+1], s[sgprAddressB+1], s81   // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadB_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdB+3], Srd127_96                 // Set bits 127_96 in SRD

/* global read addresses: addresses mxsb */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s81, s[sgprWorkGroup1], 16            // WorkGroup[01] * MT
s_mul_i32 s80, s[sgprWorkGroup1], 16               // WorkGroup[01] * MT
s_lshr_b32 s80, s80, 5                             // floor(WG*MT / 32) -> swizzle-group units
s_add_u32 s78, s[sgprSizeJ], 31                    // size + 32 - 1
s_lshr_b32 s78, s78, 5                             // roundup(size/32)
s_sub_u32 s78, s78, s80                            // numBlkToEnd = roundUp(size/32) - tileStart_blk
s_min_u32 s78, s78, 1                              // min (numBlkToEnd, roundup(MT/32))
s_sub_u32 s78, s78, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s79, s78, s[sgprStrideMXSB1J]         // numLine * stride
s_mul_i32 s78, s78, s[sgprStrideMXSB1J]            // numLine * stride
s_add_u32 s[sgprSrdMXSB+2], s78, 1024              // buffer_load limit for MXSB
s_mul_hi_u32 s81, s80, s[sgprStrideMXSB1J]         // tlu=0, scaled tile-offset by stride
s_mul_i32 s80, s80, s[sgprStrideMXSB1J]            // tlu=0, scaled tile-offset by stride
s_and_b32 s[sgprScaleStartParityMXSB], s[sgprWorkGroup1], 1 // MXSB: workgroup starts in the 2nd half of a swizzle group? (LR parity)
s_and_b32 s78, s[sgprGSU], 0x8000                  // SCC = (GSUC == 1) ?
s_cbranch_scc1 label_GSUC_MXSB                     // branch if GSUC == 1
s_mul_hi_u32 s79, 32, s[sgprGSUSumIdx]             // gsuOffset = DepthU*GSUSumIdx
s_mul_i32 s78, 32, s[sgprGSUSumIdx]                // gsuOffset = DepthU*GSUSumIdx
s_branch label_GSUC_MXSB_End
label_GSUC_MXSB:
s_lshr_b32 s[sgprLoopCounterL], s[sgprSizesSum], 10 // s[LoopCounterL] = s[sgprSizesSum] / 1024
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
s_mul_i32 s79, s[sgprLoopCounterL], s[sgprGSUSumIdx] // quotient*GSUSumIdx
s_add_u32 s78, 1, s[sgprLoopCounterL]              // quotient+1
s_add_u32 s79, s79, s[sgprGSUSumIdx+1]             // quotient*GSUSumIdx+remainder
s_mul_i32 s78, s78, s[sgprGSUSumIdx]               // (quotient+1)*GSUSumIdx
s_cmp_lt_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx < numIterPerWgRemainder
s_cselect_b32 s78, s78, s79                        // (quotient+1)*GSUSumIdx if needed
s_mul_hi_u32 s79, s78, 32                          // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
s_mul_i32 s78, s78, 32                             // gsuOffset = DepthU*accumulatedNumOfLoopCounterL
label_GSUC_MXSB_End:
s_add_u32 s80, s80, s78                            // accum GsuOffset term to tilestart
s_addc_u32 s81, s81, s79                           // accum GsuOffset term to tilestart
s_and_b32 s77, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s77, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadMXSB
s_mul_i32 s78, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadMXSB_End
s_add_u32 s78, s78, s[sgprAddressMXSB+0]           // Offsetting to the location [Lower half of address]
s_addc_u32 s79, s[sgprAddressMXSB+1], 0            // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdMXSB:sgprSrdMXSB+1], s[78:79], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[78:79], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xc4 // Load batchOffsetMXSB from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdMXSB+0], s[sgprSrdMXSB+0], s78  // Add batch offset to MXSB address (low)
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], s79 // Add batch offset to MXSB address (high)
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSB+0], s80, s[sgprSrdMXSB+0]  // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSB+1], s81, s[sgprSrdMXSB+1] // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadMXSB_End
label_StridedBatchedGemmLoadMXSB:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s79, s[sgprStrideMXSBK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s78, s[sgprStrideMXSBK], s[sgprWorkGroup2] // Stride*WG
s_add_u32 s80, s80, s78                            // accum wg term to tilestart
s_addc_u32 s81, s81, s79                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSB+0], s[sgprAddressMXSB+0], s80 // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSB+1], s[sgprAddressMXSB+1], s81 // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadMXSB_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdMXSB+3], Srd127_96              // Set bits 127_96 in SRD
/* TileInfo(tc=A, geometry=ABTilePair, mmaTileShape=[16, 128], localMMATileGrid=[1, 8], localSubtileGrid=[1, 8]) */
/* TileInfo(tc=B, geometry=ABTilePair, mmaTileShape=[16, 128], localMMATileGrid=[1, 8], localSubtileGrid=[1, 8]) */
/* TileInfo(tc=MXSA, geometry=MXScaleTilePair, mmaTileShape=[16, 4], localMMATileGrid=[1, 8], localSubtileGrid=[1, 1]) */
/* TileInfo(tc=MXSB, geometry=MXScaleTilePair, mmaTileShape=[16, 4], localMMATileGrid=[1, 8], localSubtileGrid=[1, 1]) */
/* TileInfo(tc=D, geometry=CDTile_1x1, mmaTileShape=[16, 16], localMMATileGrid=[1, 1], localSubtileGrid=[1.0, 1.0]) */
// Allocating v[1, 2] for A GR
// Allocating v[3, 5] for A LR
// Allocating v[4, 6] for A LR Swap
// Allocating v[7, 8] for B GR
// Allocating v[9, 11] for B LR
// Allocating v[10, 12] for B LR Swap
// Allocating v[13] for MXSA GR
// Allocating v[15] for MXSA LR
// Allocating v[16] for MXSA LR Swap
// Allocating v[17] for MXSB GR
// Allocating v[19] for MXSB LR
// Allocating v[20] for MXSB LR Swap
/* GR Offset Calculation for Subtile Based Tiling */
v_lshrrev_b32 v26, 0x6, v[vgprSerial]              // Wave Id
v_and_b32 v27, v[vgprSerial], 63
v_and_b32 v21, v[vgprSerial], 7                    // get col_id in wave for 16B load
v_lshrrev_b32 v23, 0x3, v27                        // row id within wave
/* Swizzling */
v_lshrrev_b32 v28, 0x3, v27                        // row id within wave
v_lshrrev_b32 v28, 0x1, v28                        // lds row id
v_and_b32 v29, v28, 0x1                            // swap_bit = ldsRowId & 1
v_lshlrev_b32 v29, 0x2, v29                        // swap_bit * 4
v_xor_b32 v21, v21, v29                            // FP8 step1: block-swap colIdA
v_mov_b32 v22, v21                                 // colIdB = colIdA
v_and_b32 v29, v26, 0x1                            // wave_half = waveId & 1
v_lshlrev_b32 v29, 0x1, v29                        // rotation = wave_half * 2
s_mov_b32 s77, 16                                  // A: row offset
v_mov_b32 v28, 0                                   // A: one wave per partition
v_mov_b32 v29, v26                                 // A: partition = waveId
v_lshlrev_b32 v28, 0x3, v28                        // A: local row offset
v_mul_lo_u32 v29, s77, v29                         // A: wave row offset
v_add_u32 v24, v28, v29                            // A: row offset
s_mov_b32 s77, 16                                  // B: row offset
v_mov_b32 v28, 0                                   // B: one wave per partition
v_mov_b32 v29, v26                                 // B: partition = waveId
v_lshlrev_b32 v28, 0x3, v28                        // B: local row offset
v_mul_lo_u32 v29, s77, v29                         // B: wave row offset
v_add_u32 v25, v28, v29                            // B: row offset
v_add_u32 v24, v23, v24                            // A: row offset
v_lshlrev_b32 v29, 0x4, v21                        // scale col_id by load_width
v_mul_lo_u32 v28, s[sgprStrideA0I], v24            // A: rowId * stride
v_lshlrev_b32 v28, 0x3, v28                        // A: rowId*stride*bpe
v_lshrrev_b32 v28, 0x3, v28                        // to bytes
v_add_u32 v1, v29, v28                             // A: GR row_offset
v_add_u32 v24, 8, v24                              // A: advance row for GR offset 1
v_and_b32 v29, v21, 0x4                            // A: block_bit = colId & 4
v_and_b32 v28, v21, 0x3                            // A: K_group = colId & 3
v_add_u32 v28, v28, 0x2                            // A: K_group + 2
v_and_b32 v28, v28, 0x3                            // A: (K_group+2) % 4
v_add_u32 v28, v28, v29                            // A: K_group_rot + block_bit
v_lshlrev_b32 v30, 0x4, v28                        // scale col_id by load_width
v_mul_lo_u32 v29, s[sgprStrideA0I], v24            // A: rowId * stride
v_lshlrev_b32 v29, 0x3, v29                        // A: rowId*stride*bpe
v_lshrrev_b32 v29, 0x3, v29                        // to bytes
v_add_u32 v2, v30, v29                             // A: GR row_offset
v_add_u32 v25, v23, v25                            // B: row offset
v_lshlrev_b32 v29, 0x4, v22                        // scale col_id by load_width
v_mul_lo_u32 v28, s[sgprStrideB1J], v25            // B: rowId * stride
v_lshlrev_b32 v28, 0x3, v28                        // B: rowId*stride*bpe
v_lshrrev_b32 v28, 0x3, v28                        // to bytes
v_add_u32 v7, v29, v28                             // B: GR row_offset
v_add_u32 v25, 8, v25                              // B: advance row for GR offset 1
v_and_b32 v29, v22, 0x4                            // B: block_bit = colId & 4
v_and_b32 v28, v22, 0x3                            // B: K_group = colId & 3
v_add_u32 v28, v28, 0x2                            // B: K_group + 2
v_and_b32 v28, v28, 0x3                            // B: (K_group+2) % 4
v_add_u32 v28, v28, v29                            // B: K_group_rot + block_bit
v_lshlrev_b32 v30, 0x4, v28                        // scale col_id by load_width
v_mul_lo_u32 v29, s[sgprStrideB1J], v25            // B: rowId * stride
v_lshlrev_b32 v29, 0x3, v29                        // B: rowId*stride*bpe
v_lshrrev_b32 v29, 0x3, v29                        // to bytes
v_add_u32 v8, v30, v29                             // B: GR row_offset
/* LR Offset Calculation for Subtile Based Tiling */
v_and_b32 v21, v[vgprSerial], 15                   // lane16 = laneId % 16
v_and_b32 v22, v[vgprSerial], 63                   // laneId
v_lshrrev_b32 v22, 0x4, v22                        // lane16Group = laneId // 16
v_lshrrev_b32 v23, 0x3, v21                        // lane16 >> 3 (1 if M-row >= 8)
v_lshlrev_b32 v23, 0x1, v23                        // rotation = 2 * (lane16 >> 3)
v_add_u32 v25, v22, v23                            // lane16Group + rotation
v_and_b32 v25, v25, 0x3                            // finalColId = (lane16Group + rotation) % 4
v_lshrrev_b32 v23, 0x1, v21                        // lane16 >> 1
v_and_b32 v23, v23, 0x1                            // swap_bit
v_lshlrev_b32 v23, 0x2, v23                        // swap_val = swap_bit * 4
v_add_u32 v25, v25, v23                            // colOffset_0 = finalColId + swap_val
v_xor_b32 v26, v25, 0x4                            // colOffset_1 = colOffset_0 ^ 4
v_lshlrev_b32 v24, 0x7, v21                        // rowOffset = lane16 * 128
v_lshlrev_b32 v3, 0x4, v25                         // A: col0 * 16
v_add_u32 v3, v3, v24                              // A: offset[0]
v_lshlrev_b32 v5, 0x4, v26                         // A: col1 * 16
v_add_u32 v5, v5, v24                              // A: offset[1]
v_lshlrev_b32 v9, 0x4, v25                         // B: col0 * 16
v_add_u32 v9, v9, v24                              // B: offset[0]
v_lshlrev_b32 v11, 0x4, v26                        // B: col1 * 16
v_add_u32 v11, v11, v24                            // B: offset[1]
v_lshrrev_b32 v21, 0x6, v[vgprSerial]              // waveId
s_mov_b32 s77, 0x800                               // A: interleave stride
v_mul_lo_u32 v21, s77, v21
v_add_u32 v3, v3, v21                              // A: wave partition LR offset
v_add_u32 v5, v5, v21                              // A: wave partition LR offset
v_lshrrev_b32 v21, 0x6, v[vgprSerial]              // waveId
s_mov_b32 s77, 0x800                               // B: interleave stride
v_mul_lo_u32 v21, s77, v21
v_add_u32 v9, v9, v21                              // B: wave partition LR offset
v_add_u32 v11, v11, v21                            // B: wave partition LR offset
s_mov_b32 s77, 16384                               // ldsStartOffsetB
v_add_u32 v9, s77, v9                              // B matrix offset in LDS
v_add_u32 v11, s77, v11                            // B matrix offset in LDS
s_mov_b32 s77, 34816                               // Store Total Lds Size for one buffer
v_add_u32 v4, v3, s77
v_xor_b32 v4, v3, v4
v_add_u32 v6, v5, s77
v_xor_b32 v6, v5, v6
v_add_u32 v10, v9, s77
v_xor_b32 v10, v9, v10
v_add_u32 v12, v11, s77
v_xor_b32 v12, v11, v12
// Computing GR Offset for MXSA
v_lshrrev_b32 v21, 0x6, v[vgprSerial]              // MXSA: groupId = serial / 64, threadId = serial % 64
v_and_b32 v13, 0x3f, v[vgprSerial]                 // MXSA: groupId = serial / 64, threadId = serial % 64
s_lshl_b32 s77, s[sgprScaleGroupSpanMXSA], 0       // *= bpe (1)
v_mul_lo_u32 v21, s77, v21                         // Apply scaleMXSA stride to each group
v_lshlrev_b32 v13, 0x4, v13                        // Scale by load width for each thread in group
v_add_u32 v13, v13, v21                            // Final offset calc
// Computing GR Offset for MXSB
v_lshrrev_b32 v21, 0x6, v[vgprSerial]              // MXSB: groupId = serial / 64, threadId = serial % 64
v_and_b32 v17, 0x3f, v[vgprSerial]                 // MXSB: groupId = serial / 64, threadId = serial % 64
s_lshl_b32 s77, s[sgprScaleGroupSpanMXSB], 0       // *= bpe (1)
v_mul_lo_u32 v21, s77, v21                         // Apply scaleMXSB stride to each group
v_lshlrev_b32 v17, 0x4, v17                        // Scale by load width for each thread in group
v_add_u32 v17, v17, v21                            // Final offset calc
/* LR Offset Calculation for Scale Tensors */
v_lshrrev_b32 v21, 0x6, v[vgprSerial]              // scale: waveId
v_and_b32 v22, 0, v21                              // scaleMXSA: waveId % 2
s_mov_b32 s77, 1024                                // scaleMXSA: scale region
v_mul_lo_u32 v15, s77, v22                         // scaleMXSA: partition offset
v_lshrrev_b32 v22, 0, v21                          // scaleMXSB: waveId / numWavesM
s_mov_b32 s77, 1024                                // scaleMXSB: scale region
v_mul_lo_u32 v19, s77, v22                         // scaleMXSB: partition offset
v_and_b32 v21, v[vgprSerial], 63                   // scale: laneId
v_lshlrev_b32 v21, 0x2, v21                        // scale: laneId * 4
v_add_u32 v15, v21, v15                            // scaleA: lrOffset = laneId * 4
v_add_u32 v19, v21, v19                            // scaleB: lrOffset = laneId * 4
s_mov_b32 s77, 0x8000                              // scale: LDS offset for A scale
v_add_u32 v15, v15, s77                            // scaleA: +=LDS offset
s_mov_b32 s77, 0x8400                              // scale: LDS offset for B scale
v_add_u32 v19, v19, s77                            // scaleB: +=LDS offset
s_mov_b32 s77, 34816                               // scale: total LDS size for swap
v_mov_b32 v14, s[sgprScaleStartParityMXSA]         // scaleMXSA: p (workgroup starts mid-group)
v_mov_b32 v16, 0x3010301                           // scaleMXSA: selector delta for a start mid-group
v_mul_lo_u32 v14, v16, v14                         // scaleMXSA: p * delta
v_mov_b32 v16, 0x3020100                           // scaleMXSA: identity byte selector
v_add_u32 v14, v14, v16                            // scaleMXSA: v_perm selector
v_mov_b32 v16, 0x8800                              // scaleMXSA: total LDS size for swap
v_add_u32 v16, v15, v16                            // scaleMXSA: LR swap
v_xor_b32 v16, v15, v16                            // scaleMXSA: LR swap
v_mov_b32 v18, s[sgprScaleStartParityMXSB]         // scaleMXSB: p (workgroup starts mid-group)
v_mov_b32 v20, 0x3010301                           // scaleMXSB: selector delta for a start mid-group
v_mul_lo_u32 v18, v20, v18                         // scaleMXSB: p * delta
v_mov_b32 v20, 0x3020100                           // scaleMXSB: identity byte selector
v_add_u32 v18, v18, v20                            // scaleMXSB: v_perm selector
v_mov_b32 v20, 0x8800                              // scaleMXSB: total LDS size for swap
v_add_u32 v20, v19, v20                            // scaleMXSB: LR swap
v_xor_b32 v20, v19, v20                            // scaleMXSB: LR swap
s_lshr_b32 s[sgprLoopCounterL], s[sgprSizesSum+0], 10 // s[sgprLoopCounterL] = s[sgprSizesSum+0] / 1024
s_and_b32 s78, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s78, 1                                // GSU == 1 ?
s_cbranch_scc1 label_GSU_1                         // branch if GSU == 1
s_and_b32 s[sgprGSUSumIdx+1], s[sgprGSU], 0xfff    // Restore GSU
v_cvt_f32_u32 v21, s[sgprGSUSumIdx+1]              // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_rcp_iflag_f32 v21, v21                           // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mov_b32 v22, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v21, v22, v21                            // 2^32 / divisor
v_cvt_u32_f32 v21, v21                             // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v22, v21, s[sgprGSUSumIdx+1]          // refine 2^32 / divisor
v_sub_u32 v22, 0, v22                              // refine 2^32 / divisor
v_mul_hi_u32 v22, v21, v22                         // refine 2^32 / divisor
v_add_u32 v21, v21, v22                            // refine 2^32 / divisor
v_mul_hi_u32 v21, s[sgprLoopCounterL], v21         // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_mul_lo_u32 v22, v21, s[sgprGSUSumIdx+1]          // s[sgprLoopCounterL] = s[sgprLoopCounterL] / s[sgprGSUSumIdx+1]
v_sub_u32 v22, s[sgprLoopCounterL], v22            // s[sgprGSUSumIdx+1] = s[sgprLoopCounterL] % s[sgprGSUSumIdx+1]
v_cmpx_ge_u32 exec, v22, s[sgprGSUSumIdx+1]        // remainder >= divisor?
v_add_u32 v21, 1, v21                              // quotient + 1
v_sub_u32 v22, v22, s[sgprGSUSumIdx+1]             // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v22, s[sgprGSUSumIdx+1]        // remainder >= divisor?
v_add_u32 v21, 1, v21                              // quotient + 1
v_sub_u32 v22, v22, s[sgprGSUSumIdx+1]             // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s[sgprLoopCounterL], v21       // quotient
v_readfirstlane_b32 s[sgprGSUSumIdx+1], v22        // remainder
s_add_u32 s78, 1, s[sgprLoopCounterL]              // tmp<-numIterMyWg+1
s_cmp_lt_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx < numIterPerWgRemainder
s_cmov_b32 s[sgprLoopCounterL], s78                // numIterMyWg++ if needed
label_GSU_1:
s_mov_b32 s[sgprOrigLoopCounter], s[sgprLoopCounterL] // copy loop counter
// Agprs used for D mma tile 0: [0, 1, 2, 3]
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // K < DepthU? skip prefetch GR to initC
s_cbranch_scc1 label_SkipPreloopGR                 // K < DepthU: skip prefetch GR, still run initC
s_cmp_eq_u32 s[sgprArgType], 0
s_cbranch_scc0 label_MxoptMt16Unsupported
s_cmp_eq_u32 s[sgprGSU], 1
s_cbranch_scc0 label_MxoptMt16Unsupported
s_cmp_eq_u32 s[sgprSizeJ], 32
s_cbranch_scc0 label_MxoptMt16Unsupported
s_cmp_eq_u32 s[sgprSizeK], 1
s_cbranch_scc0 label_MxoptMt16Unsupported
s_cmp_eq_u32 s[sgprSizeL], 5120
s_cbranch_scc0 label_MxoptMt16Unsupported
s_cmp_eq_u32 s[sgprStrideA0I], 5120
s_cbranch_scc0 label_MxoptMt16Unsupported
s_cmp_eq_u32 s[sgprStrideB1J], 5120
s_cbranch_scc0 label_MxoptMt16Unsupported
v_lshlrev_b32 v1, 4, v[vgprSerial]
s_mov_b32 s62, 16384
v_accvgpr_write_b32 acc0, 0
v_accvgpr_write_b32 acc1, 0
v_accvgpr_write_b32 acc2, 0
v_accvgpr_write_b32 acc3, 0
s_mul_i32 s30, s[sgprWorkGroup0], 160
s_mov_b32 s30, s[sgprWorkGroup0]
s_lshr_b32 s30, s30, 1
s_mul_i32 s30, s30, 160
s_add_u32 s68, s[sgprAddressMXSA], s30
s_addc_u32 s69, s[sgprAddressMXSA+1], 0
s_mov_b32 s70, 160
s_mov_b32 s71, Srd127_96
v_and_b32 v60, 63, v[vgprSerial]
v_lshlrev_b32 v60, 2, v60
v_cmpx_gt_u32 exec, 40, v[vgprSerial]
s_mov_b32 m0, 69632
s_nop 0
buffer_load_dword v60, s[68:71], 0 offen offset:0 lds
s_mov_b64 exec, -1
v_mov_b32 v60, 69632
v_and_b32 v62, 63, v[vgprSerial]
v_lshrrev_b32 v62, 4, v62
v_lshl_or_b32 v62, v62, 8, v62
v_lshl_or_b32 v62, v62, 16, v62
v_add_u32 v62, 67371008, v62
v_readfirstlane_b32 s78, v60
s_cmp_eq_u32 s78, 1
s_cbranch_scc0 label_MxoptMt16LoadW0
s_add_u32 s60, s60, 16384
s_addc_u32 s61, s61, 0
s_branch label_MxoptMt16W0Ready
label_MxoptMt16LoadW0:
buffer_load_dwordx4 v[64:67], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[68:71], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[72:75], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[76:79], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
buffer_load_dwordx4 v[80:83], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[84:87], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[88:91], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[92:95], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
buffer_load_dwordx4 v[96:99], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[100:103], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[104:107], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[108:111], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
buffer_load_dwordx4 v[112:115], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[116:119], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[120:123], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[124:127], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
label_MxoptMt16W0Ready:
s_mov_b32 m0, 16384
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:0 lds
s_mov_b32 m0, 17408
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:0 lds
s_mov_b32 m0, 18304
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:128 lds
s_mov_b32 m0, 19328
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:128 lds
s_mov_b32 m0, 20224
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:256 lds
s_mov_b32 m0, 21248
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:256 lds
s_mov_b32 m0, 22144
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:384 lds
s_mov_b32 m0, 23168
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:384 lds
s_mov_b32 m0, 24064
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:512 lds
s_mov_b32 m0, 25088
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:512 lds
s_mov_b32 m0, 25984
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:640 lds
s_mov_b32 m0, 27008
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:640 lds
s_mov_b32 m0, 27904
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:768 lds
s_mov_b32 m0, 28928
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:768 lds
s_mov_b32 m0, 29824
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:896 lds
s_mov_b32 m0, 30848
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:896 lds
s_add_u32 s64, s64, 1024
s_addc_u32 s65, s65, 0
s_mov_b32 m0, 33792
s_nop 0
buffer_load_dwordx4 v17, s[72:75], 0 offen offset:0 lds
s_add_u32 s72, s72, 1024
s_addc_u32 s73, s73, 0
buffer_load_dwordx4 v[128:131], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[132:135], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[136:139], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[140:143], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
buffer_load_dwordx4 v[144:147], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[148:151], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[152:155], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[156:159], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
buffer_load_dwordx4 v[160:163], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[164:167], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[168:171], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[172:175], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
buffer_load_dwordx4 v[176:179], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[180:183], v1, s[60:63], 0 offen offset:1024 nt
buffer_load_dwordx4 v[184:187], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[188:191], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_mov_b32 m0, 51200
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:0 lds
s_mov_b32 m0, 52224
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:0 lds
s_mov_b32 m0, 53120
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:128 lds
s_mov_b32 m0, 54144
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:128 lds
s_mov_b32 m0, 55040
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:256 lds
s_mov_b32 m0, 56064
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:256 lds
s_mov_b32 m0, 56960
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:384 lds
s_mov_b32 m0, 57984
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:384 lds
s_mov_b32 m0, 58880
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:512 lds
s_mov_b32 m0, 59904
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:512 lds
s_mov_b32 m0, 60800
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:640 lds
s_mov_b32 m0, 61824
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:640 lds
s_mov_b32 m0, 62720
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:768 lds
s_mov_b32 m0, 63744
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:768 lds
s_mov_b32 m0, 64640
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:896 lds
s_mov_b32 m0, 65664
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:896 lds
s_add_u32 s64, s64, 1024
s_addc_u32 s65, s65, 0
s_mov_b32 m0, 68608
s_nop 0
buffer_load_dwordx4 v17, s[72:75], 0 offen offset:0 lds
s_add_u32 s72, s72, 1024
s_addc_u32 s73, s73, 0
/* consume K tile 0 */
s_waitcnt vmcnt(33)
s_barrier
ds_read_b32 v24, v60 offset:0
ds_read_b32 v56, v60 offset:4
ds_read_b32 v25, v60 offset:8
ds_read_b32 v57, v60 offset:12
ds_read_b32 v26, v60 offset:16
ds_read_b32 v58, v60 offset:20
ds_read_b32 v27, v60 offset:24
ds_read_b32 v59, v60 offset:28
ds_read_b32 v28, v19 offset:0
ds_read_b32 v29, v19 offset:256
ds_read_b32 v30, v19 offset:512
ds_read_b32 v31, v19 offset:768
s_waitcnt lgkmcnt(0)
v_perm_b32 v24, v56, v24, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v28, v28, v28, v18
v_perm_b32 v25, v57, v25, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v29, v29, v29, v18
v_perm_b32 v26, v58, v26, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v30, v30, v30, v18
v_perm_b32 v27, v59, v27, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v31, v31, v31, v18
ds_read_b128 v[192:195], v9 offset:0
ds_read_b128 v[196:199], v11 offset:0
ds_read_b128 v[200:203], v9 offset:2048
ds_read_b128 v[204:207], v11 offset:2048
s_mov_b32 m0, 16384
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:0 lds
s_mov_b32 m0, 17408
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:0 lds
s_mov_b32 m0, 18304
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:128 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[64:71], v[192:199], acc[0:3], v24, v28 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[208:211], v9 offset:4096
ds_read_b128 v[212:215], v11 offset:4096
s_nop 7
s_nop 7
buffer_load_dwordx4 v[64:67], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[68:71], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 19328
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:128 lds
s_mov_b32 m0, 20224
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:256 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[72:79], v[200:207], acc[0:3], v24, v28 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[216:219], v9 offset:6144
ds_read_b128 v[220:223], v11 offset:6144
s_nop 7
s_nop 7
buffer_load_dwordx4 v[72:75], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[76:79], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_mov_b32 m0, 21248
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:256 lds
s_mov_b32 m0, 22144
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:384 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[80:87], v[208:215], acc[0:3], v25, v29 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[224:227], v9 offset:8192
ds_read_b128 v[228:231], v11 offset:8192
s_nop 7
s_nop 7
buffer_load_dwordx4 v[80:83], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[84:87], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 23168
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:384 lds
s_mov_b32 m0, 24064
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:512 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[88:95], v[216:223], acc[0:3], v25, v29 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[232:235], v9 offset:10240
ds_read_b128 v[236:239], v11 offset:10240
s_nop 7
s_nop 7
buffer_load_dwordx4 v[88:91], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[92:95], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_mov_b32 m0, 25088
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:512 lds
s_mov_b32 m0, 25984
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:640 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[96:103], v[224:231], acc[0:3], v26, v30 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[240:243], v9 offset:12288
ds_read_b128 v[244:247], v11 offset:12288
s_nop 7
s_nop 7
buffer_load_dwordx4 v[96:99], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[100:103], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 27008
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:640 lds
s_mov_b32 m0, 27904
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:768 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[104:111], v[232:239], acc[0:3], v26, v30 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[248:251], v9 offset:14336
ds_read_b128 v[252:255], v11 offset:14336
s_nop 7
s_nop 7
buffer_load_dwordx4 v[104:107], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[108:111], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_mov_b32 m0, 28928
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:768 lds
s_mov_b32 m0, 29824
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:896 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[112:119], v[240:247], acc[0:3], v27, v31 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
s_nop 7
s_nop 7
buffer_load_dwordx4 v[112:115], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[116:119], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 30848
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:896 lds
s_add_u32 s64, s64, 1024
s_addc_u32 s65, s65, 0
s_mov_b32 m0, 33792
s_nop 0
buffer_load_dwordx4 v17, s[72:75], 0 offen offset:0 lds
s_add_u32 s72, s72, 1024
s_addc_u32 s73, s73, 0
s_waitcnt lgkmcnt(0)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[120:127], v[248:255], acc[0:3], v27, v31 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
s_nop 7
s_nop 7
buffer_load_dwordx4 v[120:123], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[124:127], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_nop 7
s_nop 7
/* consume K tile 1 */
s_waitcnt vmcnt(33)
s_barrier
ds_read_b32 v24, v60 offset:32
ds_read_b32 v56, v60 offset:36
ds_read_b32 v25, v60 offset:40
ds_read_b32 v57, v60 offset:44
ds_read_b32 v26, v60 offset:48
ds_read_b32 v58, v60 offset:52
ds_read_b32 v27, v60 offset:56
ds_read_b32 v59, v60 offset:60
ds_read_b32 v28, v19 offset:34816
ds_read_b32 v29, v19 offset:35072
ds_read_b32 v30, v19 offset:35328
ds_read_b32 v31, v19 offset:35584
s_waitcnt lgkmcnt(0)
v_perm_b32 v24, v56, v24, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v28, v28, v28, v18
v_perm_b32 v25, v57, v25, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v29, v29, v29, v18
v_perm_b32 v26, v58, v26, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v30, v30, v30, v18
v_perm_b32 v27, v59, v27, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v31, v31, v31, v18
ds_read_b128 v[192:195], v9 offset:34816
ds_read_b128 v[196:199], v11 offset:34816
ds_read_b128 v[200:203], v9 offset:36864
ds_read_b128 v[204:207], v11 offset:36864
s_mov_b32 m0, 51200
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:0 lds
s_mov_b32 m0, 52224
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:0 lds
s_mov_b32 m0, 53120
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:128 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[128:135], v[192:199], acc[0:3], v24, v28 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[208:211], v9 offset:38912
ds_read_b128 v[212:215], v11 offset:38912
s_nop 7
s_nop 7
buffer_load_dwordx4 v[128:131], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[132:135], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 54144
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:128 lds
s_mov_b32 m0, 55040
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:256 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[136:143], v[200:207], acc[0:3], v24, v28 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[216:219], v9 offset:40960
ds_read_b128 v[220:223], v11 offset:40960
s_nop 7
s_nop 7
buffer_load_dwordx4 v[136:139], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[140:143], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_mov_b32 m0, 56064
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:256 lds
s_mov_b32 m0, 56960
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:384 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[144:151], v[208:215], acc[0:3], v25, v29 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[224:227], v9 offset:43008
ds_read_b128 v[228:231], v11 offset:43008
s_nop 7
s_nop 7
buffer_load_dwordx4 v[144:147], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[148:151], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 57984
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:384 lds
s_mov_b32 m0, 58880
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:512 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[152:159], v[216:223], acc[0:3], v25, v29 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[232:235], v9 offset:45056
ds_read_b128 v[236:239], v11 offset:45056
s_nop 7
s_nop 7
buffer_load_dwordx4 v[152:155], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[156:159], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_mov_b32 m0, 59904
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:512 lds
s_mov_b32 m0, 60800
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:640 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[160:167], v[224:231], acc[0:3], v26, v30 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[240:243], v9 offset:47104
ds_read_b128 v[244:247], v11 offset:47104
s_nop 7
s_nop 7
buffer_load_dwordx4 v[160:163], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[164:167], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 61824
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:640 lds
s_mov_b32 m0, 62720
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:768 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[168:175], v[232:239], acc[0:3], v26, v30 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[248:251], v9 offset:49152
ds_read_b128 v[252:255], v11 offset:49152
s_nop 7
s_nop 7
buffer_load_dwordx4 v[168:171], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[172:175], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_mov_b32 m0, 63744
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:768 lds
s_mov_b32 m0, 64640
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:896 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[176:183], v[240:247], acc[0:3], v27, v31 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
s_nop 7
s_nop 7
buffer_load_dwordx4 v[176:179], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[180:183], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 65664
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:896 lds
s_add_u32 s64, s64, 1024
s_addc_u32 s65, s65, 0
s_mov_b32 m0, 68608
s_nop 0
buffer_load_dwordx4 v17, s[72:75], 0 offen offset:0 lds
s_add_u32 s72, s72, 1024
s_addc_u32 s73, s73, 0
s_waitcnt lgkmcnt(0)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[184:191], v[248:255], acc[0:3], v27, v31 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
s_nop 7
s_nop 7
buffer_load_dwordx4 v[184:187], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[188:191], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_nop 7
s_nop 7
/* consume K tile 2 */
s_waitcnt vmcnt(33)
s_barrier
ds_read_b32 v24, v60 offset:64
ds_read_b32 v56, v60 offset:68
ds_read_b32 v25, v60 offset:72
ds_read_b32 v57, v60 offset:76
ds_read_b32 v26, v60 offset:80
ds_read_b32 v58, v60 offset:84
ds_read_b32 v27, v60 offset:88
ds_read_b32 v59, v60 offset:92
ds_read_b32 v28, v19 offset:0
ds_read_b32 v29, v19 offset:256
ds_read_b32 v30, v19 offset:512
ds_read_b32 v31, v19 offset:768
s_waitcnt lgkmcnt(0)
v_perm_b32 v24, v56, v24, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v28, v28, v28, v18
v_perm_b32 v25, v57, v25, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v29, v29, v29, v18
v_perm_b32 v26, v58, v26, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v30, v30, v30, v18
v_perm_b32 v27, v59, v27, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v31, v31, v31, v18
ds_read_b128 v[192:195], v9 offset:0
ds_read_b128 v[196:199], v11 offset:0
ds_read_b128 v[200:203], v9 offset:2048
ds_read_b128 v[204:207], v11 offset:2048
s_mov_b32 m0, 16384
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:0 lds
s_mov_b32 m0, 17408
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:0 lds
s_mov_b32 m0, 18304
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:128 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[64:71], v[192:199], acc[0:3], v24, v28 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[208:211], v9 offset:4096
ds_read_b128 v[212:215], v11 offset:4096
s_nop 7
s_nop 7
buffer_load_dwordx4 v[64:67], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[68:71], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 19328
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:128 lds
s_mov_b32 m0, 20224
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:256 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[72:79], v[200:207], acc[0:3], v24, v28 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[216:219], v9 offset:6144
ds_read_b128 v[220:223], v11 offset:6144
s_nop 7
s_nop 7
buffer_load_dwordx4 v[72:75], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[76:79], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_mov_b32 m0, 21248
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:256 lds
s_mov_b32 m0, 22144
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:384 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[80:87], v[208:215], acc[0:3], v25, v29 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[224:227], v9 offset:8192
ds_read_b128 v[228:231], v11 offset:8192
s_nop 7
s_nop 7
buffer_load_dwordx4 v[80:83], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[84:87], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 23168
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:384 lds
s_mov_b32 m0, 24064
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:512 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[88:95], v[216:223], acc[0:3], v25, v29 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[232:235], v9 offset:10240
ds_read_b128 v[236:239], v11 offset:10240
s_nop 7
s_nop 7
buffer_load_dwordx4 v[88:91], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[92:95], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_mov_b32 m0, 25088
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:512 lds
s_mov_b32 m0, 25984
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:640 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[96:103], v[224:231], acc[0:3], v26, v30 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[240:243], v9 offset:12288
ds_read_b128 v[244:247], v11 offset:12288
s_nop 7
s_nop 7
buffer_load_dwordx4 v[96:99], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[100:103], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 27008
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:640 lds
s_mov_b32 m0, 27904
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:768 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[104:111], v[232:239], acc[0:3], v26, v30 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[248:251], v9 offset:14336
ds_read_b128 v[252:255], v11 offset:14336
s_nop 7
s_nop 7
buffer_load_dwordx4 v[104:107], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[108:111], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_mov_b32 m0, 28928
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:768 lds
s_mov_b32 m0, 29824
s_nop 0
buffer_load_dwordx4 v7, s[64:67], 0 offen offset:896 lds
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[112:119], v[240:247], acc[0:3], v27, v31 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
s_nop 7
s_nop 7
buffer_load_dwordx4 v[112:115], v1, s[60:63], 0 offen offset:0 nt
buffer_load_dwordx4 v[116:119], v1, s[60:63], 0 offen offset:1024 nt
s_mov_b32 m0, 30848
s_nop 0
buffer_load_dwordx4 v8, s[64:67], 0 offen offset:896 lds
s_add_u32 s64, s64, 1024
s_addc_u32 s65, s65, 0
s_mov_b32 m0, 33792
s_nop 0
buffer_load_dwordx4 v17, s[72:75], 0 offen offset:0 lds
s_add_u32 s72, s72, 1024
s_addc_u32 s73, s73, 0
s_waitcnt lgkmcnt(0)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[120:127], v[248:255], acc[0:3], v27, v31 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
s_nop 7
s_nop 7
buffer_load_dwordx4 v[120:123], v1, s[60:63], 0 offen offset:2048 nt
buffer_load_dwordx4 v[124:127], v1, s[60:63], 0 offen offset:3072 nt
s_add_u32 s60, s60, 4096
s_addc_u32 s61, s61, 0
s_nop 7
s_nop 7
/* consume K tile 3 */
s_waitcnt vmcnt(33)
s_barrier
ds_read_b32 v24, v60 offset:96
ds_read_b32 v56, v60 offset:100
ds_read_b32 v25, v60 offset:104
ds_read_b32 v57, v60 offset:108
ds_read_b32 v26, v60 offset:112
ds_read_b32 v58, v60 offset:116
ds_read_b32 v27, v60 offset:120
ds_read_b32 v59, v60 offset:124
ds_read_b32 v28, v19 offset:34816
ds_read_b32 v29, v19 offset:35072
ds_read_b32 v30, v19 offset:35328
ds_read_b32 v31, v19 offset:35584
s_waitcnt lgkmcnt(0)
v_perm_b32 v24, v56, v24, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v28, v28, v28, v18
v_perm_b32 v25, v57, v25, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v29, v29, v29, v18
v_perm_b32 v26, v58, v26, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v30, v30, v30, v18
v_perm_b32 v27, v59, v27, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v31, v31, v31, v18
ds_read_b128 v[192:195], v9 offset:34816
ds_read_b128 v[196:199], v11 offset:34816
ds_read_b128 v[200:203], v9 offset:36864
ds_read_b128 v[204:207], v11 offset:36864
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[128:135], v[192:199], acc[0:3], v24, v28 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[208:211], v9 offset:38912
ds_read_b128 v[212:215], v11 offset:38912
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[136:143], v[200:207], acc[0:3], v24, v28 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[216:219], v9 offset:40960
ds_read_b128 v[220:223], v11 offset:40960
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[144:151], v[208:215], acc[0:3], v25, v29 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[224:227], v9 offset:43008
ds_read_b128 v[228:231], v11 offset:43008
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[152:159], v[216:223], acc[0:3], v25, v29 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[232:235], v9 offset:45056
ds_read_b128 v[236:239], v11 offset:45056
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[160:167], v[224:231], acc[0:3], v26, v30 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[240:243], v9 offset:47104
ds_read_b128 v[244:247], v11 offset:47104
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[168:175], v[232:239], acc[0:3], v26, v30 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[248:251], v9 offset:49152
ds_read_b128 v[252:255], v11 offset:49152
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[176:183], v[240:247], acc[0:3], v27, v31 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
s_waitcnt lgkmcnt(0)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[184:191], v[248:255], acc[0:3], v27, v31 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
s_nop 7
s_nop 7
/* consume K tile 4 */
s_waitcnt vmcnt(0)
s_barrier
ds_read_b32 v24, v60 offset:128
ds_read_b32 v56, v60 offset:132
ds_read_b32 v25, v60 offset:136
ds_read_b32 v57, v60 offset:140
ds_read_b32 v26, v60 offset:144
ds_read_b32 v58, v60 offset:148
ds_read_b32 v27, v60 offset:152
ds_read_b32 v59, v60 offset:156
ds_read_b32 v28, v19 offset:0
ds_read_b32 v29, v19 offset:256
ds_read_b32 v30, v19 offset:512
ds_read_b32 v31, v19 offset:768
s_waitcnt lgkmcnt(0)
v_perm_b32 v24, v56, v24, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v28, v28, v28, v18
v_perm_b32 v25, v57, v25, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v29, v29, v29, v18
v_perm_b32 v26, v58, v26, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v30, v30, v30, v18
v_perm_b32 v27, v59, v27, v62                      // duplicate each compact K-half scale byte for native MFMA selectors
v_perm_b32 v31, v31, v31, v18
ds_read_b128 v[192:195], v9 offset:0
ds_read_b128 v[196:199], v11 offset:0
ds_read_b128 v[200:203], v9 offset:2048
ds_read_b128 v[204:207], v11 offset:2048
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[64:71], v[192:199], acc[0:3], v24, v28 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[208:211], v9 offset:4096
ds_read_b128 v[212:215], v11 offset:4096
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[72:79], v[200:207], acc[0:3], v24, v28 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[216:219], v9 offset:6144
ds_read_b128 v[220:223], v11 offset:6144
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[80:87], v[208:215], acc[0:3], v25, v29 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[224:227], v9 offset:8192
ds_read_b128 v[228:231], v11 offset:8192
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[88:95], v[216:223], acc[0:3], v25, v29 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[232:235], v9 offset:10240
ds_read_b128 v[236:239], v11 offset:10240
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[96:103], v[224:231], acc[0:3], v26, v30 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
ds_read_b128 v[240:243], v9 offset:12288
ds_read_b128 v[244:247], v11 offset:12288
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[104:111], v[232:239], acc[0:3], v26, v30 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
ds_read_b128 v[248:251], v9 offset:14336
ds_read_b128 v[252:255], v11 offset:14336
s_waitcnt lgkmcnt(2)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[112:119], v[240:247], acc[0:3], v27, v31 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0
s_waitcnt lgkmcnt(0)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[120:127], v[248:255], acc[0:3], v27, v31 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0
s_nop 7
s_nop 7
s_branch label_Summation_End_0
label_MxoptMt16Unsupported:
s_endpgm                                           // Preshuffled weights cannot enter the plain fallback
/* PRELOOP start */
/* partition=0 subIterK=0 */
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1920
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2944
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3840
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 nt lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4864
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 nt lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5760
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 nt lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6784
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 nt lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 7680
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:512 nt lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 8704
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:512 nt lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 9600
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:640 nt lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 10624
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:640 nt lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 11520
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:768 nt lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 12544
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:768 nt lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 13440
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:896 nt lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 14464
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:896 nt lds // grBaseId = 14, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1920
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2944
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3840
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4864
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 5760
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6784
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7680
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:512 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8704
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:512 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 9600
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:640 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10624
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:640 lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11520
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:768 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12544
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:768 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 13440
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:896 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14464
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:896 lds // grBaseId = 14, i= 1
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
buffer_load_dwordx4 v17, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 s[sgprSrdA], s[sgprSrdA], 1024           // A: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
/* Emit code to swap A GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 1024           // B: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Scale SRD update: MXSA += 1024 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 1024     // MXSA: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], 1024 // shrink num_records in lock-step with base advance
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale SRD update: MXSB += 1024 */
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 1024     // MXSB: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
/* Emit code to swap MXSB GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
label_SkipPreloopGR:
/* Init D vgprTiles to zero */
v_accvgpr_write acc0, 0                            // initD zero-src v0
v_accvgpr_write acc1, 0                            // initD zero-src v1
v_accvgpr_write acc2, 0                            // initD zero-src v2
v_accvgpr_write acc3, 0                            // initD zero-src v3
v_accvgpr_write acc0, 0                            // initD
v_accvgpr_write acc1, 0                            // initD
v_accvgpr_write acc2, 0                            // initD
v_accvgpr_write acc3, 0                            // initD
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // K < DepthU? initC done, run tail only
s_cbranch_scc1 label_SkipToEnd                     // K < DepthU: jump to tail loop
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[24:27], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b32 v21, v15 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v23, v19 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
s_cmp_le_u32 s[sgprLoopCounterL], 1                // LoopCounter LE 1?
s_cbranch_scc1 label_SkipToNLL                     // skip to NLL
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
buffer_load_dwordx4 v17, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1920
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2944
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1920
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2944
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3840
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 nt lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4864
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 nt lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3840
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4864
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5760
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 nt lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6784
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 nt lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 5760
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6784
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 7680
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:512 nt lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 8704
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:512 nt lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7680
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:512 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8704
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:512 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 9600
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:640 nt lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 10624
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:640 nt lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 9600
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:640 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10624
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:640 lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 11520
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:768 nt lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 12544
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:768 nt lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11520
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:768 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12544
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:768 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 13440
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:896 nt lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 14464
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:896 nt lds // grBaseId = 14, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 13440
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:896 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14464
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:896 lds // grBaseId = 14, i= 1
s_cmp_le_u32 s[sgprLoopCounterL], 2                // LoopCounter LE 2?
s_cbranch_scc1 label_SkipToNGLL                    // skip to NGLL
/* PRELOOP end */
/* MAINLOOP */
.align 16
label_LoopBeginL:
/* MAINLOOP_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v21, v14, v21                        // compact scale lane-byte selector
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_perm_b32 v23, v23, v23, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(60)                                // Wait GR (per-subIterK): A=14 B=14 SA=2 SB=2
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:2048              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:2048              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:2048              // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:2048             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b32 v22, v15 offset:256                    // scaleMXSA[group0,K=2]: load 4B from LDS
s_barrier                                          // Barrier
s_add_u32 s[sgprSrdA], s[sgprSrdA], 1024           // A: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
/* Emit code to swap A GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 1024           // B: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(60)                                // Wait GR (per-subIterK): A=14 B=14 SA=2 SB=2
s_barrier                                          // Barrier
ds_read_b128 v[24:27], v3 offset:4096              // SubtileA[0, 2] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:4096              // SubtileA[0, 2] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:4096              // SubtileB[0, 2] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:4096             // SubtileB[0, 2] subIterK=0 read=1
ds_read_b32 v56, v19 offset:256                    // scaleMXSB[group0,K=2]: load 4B from LDS
s_barrier                                          // Barrier
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1920
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2944
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 1
/* partition=0 subIterK=2 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_lshrrev_b32 v23, v14, v23                        // compact scale lane-byte selector
v_perm_b32 v56, v56, v56, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=2] * B[0,K=2]
s_waitcnt vmcnt(57)                                // Wait GR (per-subIterK): A=14 B=13 SA=1 SB=2
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:6144              // SubtileA[0, 3] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:6144              // SubtileA[0, 3] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:6144              // SubtileB[0, 3] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:6144             // SubtileB[0, 3] subIterK=0 read=1
ds_read_b32 v21, v15 offset:512                    // scaleMXSA[group0,K=4]: load 4B from LDS
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1920
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2944
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 2, i= 1
s_barrier                                          // Barrier
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3840
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 nt lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4864
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 nt lds // grBaseId = 4, i= 1
/* partition=0 subIterK=3 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=3] * B[0,K=3]
s_waitcnt vmcnt(57)                                // Wait GR (per-subIterK): A=14 B=13 SA=1 SB=2
s_barrier                                          // Barrier
ds_read_b128 v[24:27], v3 offset:8192              // SubtileA[0, 4] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:8192              // SubtileA[0, 4] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:8192              // SubtileB[0, 4] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:8192             // SubtileB[0, 4] subIterK=0 read=1
ds_read_b32 v23, v19 offset:512                    // scaleMXSB[group0,K=4]: load 4B from LDS
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3840
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4864
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 4, i= 1
s_barrier                                          // Barrier
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5760
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 nt lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6784
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 nt lds // grBaseId = 6, i= 1
/* partition=0 subIterK=4 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v21, v14, v21                        // compact scale lane-byte selector
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_perm_b32 v23, v23, v23, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=4] * B[0,K=4]
s_waitcnt vmcnt(56)                                // Wait GR (per-subIterK): A=14 B=13 SA=1 SB=1
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:10240             // SubtileA[0, 5] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:10240             // SubtileA[0, 5] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:10240             // SubtileB[0, 5] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:10240            // SubtileB[0, 5] subIterK=0 read=1
ds_read_b32 v22, v15 offset:768                    // scaleMXSA[group0,K=6]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
/* Scale SRD update: MXSA += 1024 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 1024     // MXSA: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], 1024 // shrink num_records in lock-step with base advance
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 5760
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6784
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 7680
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:512 nt lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 8704
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:512 nt lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7680
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:512 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8704
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:512 lds // grBaseId = 8, i= 1
/* partition=0 subIterK=5 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=5] * B[0,K=5]
s_waitcnt vmcnt(59)                                // Wait GR (per-subIterK): A=14 B=14 SA=2 SB=1
s_barrier                                          // Barrier
ds_read_b128 v[24:27], v3 offset:12288             // SubtileA[0, 6] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:12288             // SubtileA[0, 6] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:12288             // SubtileB[0, 6] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:12288            // SubtileB[0, 6] subIterK=0 read=1
ds_read_b32 v56, v19 offset:768                    // scaleMXSB[group0,K=6]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
/* Scale SRD update: MXSB += 1024 */
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 1024     // MXSB: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
/* Emit code to swap MXSB GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
buffer_load_dwordx4 v17, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 9600
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:640 nt lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 10624
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:640 nt lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 9600
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:640 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10624
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:640 lds // grBaseId = 10, i= 1
/* partition=0 subIterK=6 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_lshrrev_b32 v23, v14, v23                        // compact scale lane-byte selector
v_perm_b32 v56, v56, v56, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=6] * B[0,K=6]
s_waitcnt vmcnt(60)                                // Wait GR (per-subIterK): A=14 B=14 SA=2 SB=2
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:14336             // SubtileA[0, 7] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:14336             // SubtileA[0, 7] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:14336             // SubtileB[0, 7] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:14336            // SubtileB[0, 7] subIterK=0 read=1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 11520
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:768 nt lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 12544
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:768 nt lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11520
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:768 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12544
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:768 lds // grBaseId = 12, i= 1
/* partition=0 subIterK=7 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=7] * B[0,K=7]
s_waitcnt vmcnt(42)                                // Wait GR (per-subIterK): A=10 B=10 SA=1 SB=1
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v3, v3, v4
v_xor_b32 v5, v5, v6
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v9, v9, v10
v_xor_b32 v11, v11, v12
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v15, v15, v16
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v19, v19, v20
ds_read_b128 v[24:27], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b32 v21, v15 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v23, v19 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
s_barrier                                          // Barrier
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 13440
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:896 nt lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 14464
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:896 nt lds // grBaseId = 14, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 13440
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:896 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14464
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:896 lds // grBaseId = 14, i= 1
/* MAINLOOP_C0 end */
s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], 1 // dec counterL (copy 0)
s_cmp_eq_u32 s[sgprLoopCounterL], 2                // counterL == 2? (copy 0 exit)
s_cbranch_scc0 label_LoopBeginL                    // restart mainloop
label_SkipMainloop:
label_SkipToNGLL:
/* NGLL_C0 */
/* NGLL_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v21, v14, v21                        // compact scale lane-byte selector
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_perm_b32 v23, v23, v23, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:2048              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:2048              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:2048              // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:2048             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b32 v22, v15 offset:256                    // scaleMXSA[group0,K=2]: load 4B from LDS
s_barrier                                          // Barrier
s_add_u32 s[sgprSrdA], s[sgprSrdA], 1024           // A: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
/* Emit code to swap A GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 1024           // B: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[24:27], v3 offset:4096              // SubtileA[0, 2] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:4096              // SubtileA[0, 2] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:4096              // SubtileB[0, 2] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:4096             // SubtileB[0, 2] subIterK=0 read=1
ds_read_b32 v56, v19 offset:256                    // scaleMXSB[group0,K=2]: load 4B from LDS
s_barrier                                          // Barrier
/* partition=0 subIterK=2 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_lshrrev_b32 v23, v14, v23                        // compact scale lane-byte selector
v_perm_b32 v56, v56, v56, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=2] * B[0,K=2]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:6144              // SubtileA[0, 3] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:6144              // SubtileA[0, 3] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:6144              // SubtileB[0, 3] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:6144             // SubtileB[0, 3] subIterK=0 read=1
ds_read_b32 v21, v15 offset:512                    // scaleMXSA[group0,K=4]: load 4B from LDS
s_barrier                                          // Barrier
/* partition=0 subIterK=3 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=3] * B[0,K=3]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[24:27], v3 offset:8192              // SubtileA[0, 4] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:8192              // SubtileA[0, 4] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:8192              // SubtileB[0, 4] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:8192             // SubtileB[0, 4] subIterK=0 read=1
ds_read_b32 v23, v19 offset:512                    // scaleMXSB[group0,K=4]: load 4B from LDS
s_barrier                                          // Barrier
/* partition=0 subIterK=4 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v21, v14, v21                        // compact scale lane-byte selector
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_perm_b32 v23, v23, v23, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=4] * B[0,K=4]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:10240             // SubtileA[0, 5] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:10240             // SubtileA[0, 5] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:10240             // SubtileB[0, 5] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:10240            // SubtileB[0, 5] subIterK=0 read=1
ds_read_b32 v22, v15 offset:768                    // scaleMXSA[group0,K=6]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
/* Scale SRD update: MXSA += 1024 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 1024     // MXSA: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], 1024 // shrink num_records in lock-step with base advance
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* partition=0 subIterK=5 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=5] * B[0,K=5]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[24:27], v3 offset:12288             // SubtileA[0, 6] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:12288             // SubtileA[0, 6] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:12288             // SubtileB[0, 6] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:12288            // SubtileB[0, 6] subIterK=0 read=1
ds_read_b32 v56, v19 offset:768                    // scaleMXSB[group0,K=6]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
/* Scale SRD update: MXSB += 1024 */
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 1024     // MXSB: advance SRD by 1024 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
/* Emit code to swap MXSB GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
/* partition=0 subIterK=6 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_lshrrev_b32 v23, v14, v23                        // compact scale lane-byte selector
v_perm_b32 v56, v56, v56, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=6] * B[0,K=6]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:14336             // SubtileA[0, 7] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:14336             // SubtileA[0, 7] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:14336             // SubtileB[0, 7] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:14336            // SubtileB[0, 7] subIterK=0 read=1
/* partition=0 subIterK=7 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=7] * B[0,K=7]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v3, v3, v4
v_xor_b32 v5, v5, v6
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v9, v9, v10
v_xor_b32 v11, v11, v12
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v15, v15, v16
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v19, v19, v20
ds_read_b128 v[24:27], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b32 v21, v15 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v23, v19 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
s_barrier                                          // Barrier
/* NGLL_C0 end */
label_SkipToNLL:
/* NLL_C0 */
/* NLL_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v21, v14, v21                        // compact scale lane-byte selector
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_perm_b32 v23, v23, v23, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:2048              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:2048              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:2048              // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:2048             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b32 v22, v15 offset:256                    // scaleMXSA[group0,K=2]: load 4B from LDS
s_barrier                                          // Barrier
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[24:27], v3 offset:4096              // SubtileA[0, 2] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:4096              // SubtileA[0, 2] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:4096              // SubtileB[0, 2] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:4096             // SubtileB[0, 2] subIterK=0 read=1
ds_read_b32 v56, v19 offset:256                    // scaleMXSB[group0,K=2]: load 4B from LDS
s_barrier                                          // Barrier
/* partition=0 subIterK=2 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_lshrrev_b32 v23, v14, v23                        // compact scale lane-byte selector
v_perm_b32 v56, v56, v56, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=2] * B[0,K=2]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:6144              // SubtileA[0, 3] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:6144              // SubtileA[0, 3] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:6144              // SubtileB[0, 3] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:6144             // SubtileB[0, 3] subIterK=0 read=1
ds_read_b32 v21, v15 offset:512                    // scaleMXSA[group0,K=4]: load 4B from LDS
/* partition=0 subIterK=3 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=3] * B[0,K=3]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[24:27], v3 offset:8192              // SubtileA[0, 4] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:8192              // SubtileA[0, 4] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:8192              // SubtileB[0, 4] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:8192             // SubtileB[0, 4] subIterK=0 read=1
ds_read_b32 v23, v19 offset:512                    // scaleMXSB[group0,K=4]: load 4B from LDS
/* partition=0 subIterK=4 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v21, v14, v21                        // compact scale lane-byte selector
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_perm_b32 v23, v23, v23, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=4] * B[0,K=4]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:10240             // SubtileA[0, 5] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:10240             // SubtileA[0, 5] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:10240             // SubtileB[0, 5] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:10240            // SubtileB[0, 5] subIterK=0 read=1
ds_read_b32 v22, v15 offset:768                    // scaleMXSA[group0,K=6]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
/* partition=0 subIterK=5 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v21, v23 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=5] * B[0,K=5]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[24:27], v3 offset:12288             // SubtileA[0, 6] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:12288             // SubtileA[0, 6] subIterK=0 read=1
ds_read_b128 v[40:43], v9 offset:12288             // SubtileB[0, 6] subIterK=0 read=0
ds_read_b128 v[44:47], v11 offset:12288            // SubtileB[0, 6] subIterK=0 read=1
ds_read_b32 v56, v19 offset:768                    // scaleMXSB[group0,K=6]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
/* partition=0 subIterK=6 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_lshrrev_b32 v23, v14, v23                        // compact scale lane-byte selector
v_perm_b32 v56, v56, v56, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[40:47], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=6] * B[0,K=6]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[32:35], v3 offset:14336             // SubtileA[0, 7] subIterK=0 read=0
ds_read_b128 v[36:39], v5 offset:14336             // SubtileA[0, 7] subIterK=0 read=1
ds_read_b128 v[48:51], v9 offset:14336             // SubtileB[0, 7] subIterK=0 read=0
ds_read_b128 v[52:55], v11 offset:14336            // SubtileB[0, 7] subIterK=0 read=1
/* partition=0 subIterK=7 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[32:39], v[48:55], acc[0:3], v22, v56 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=7] * B[0,K=7]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v3, v3, v4
v_xor_b32 v5, v5, v6
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v9, v9, v10
v_xor_b32 v11, v11, v12
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v15, v15, v16
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v19, v19, v20
s_barrier                                          // Barrier
/* NLL_C0 end */
s_branch label_SkipToEnd                           // skip other exit paths
label_SkipToEnd:

// numIterL = LOCAL_SPLITU * min(sizeL % LOCAL_DEPTHU, DEPTHU / LOCAL_SPLITU)
s_and_b32 s[sgprLoopCounterL], 1023, s[sgprSizesSum+0] // s[sgprLoopCounterL] = s[sgprSizesSum+0] % 1024
s_and_b32 s78, s[sgprGSU], 0x8000                  // SCC = (GSUC == 1) ?
s_cbranch_scc1 label_GSUC_TL                       // branch if GSUC == 1
s_cmp_lg_u32 s[sgprGSUSumIdx], s[sgprGSUSumIdx+1]  // gsuSumIdx == numIterPerWgRemainder
s_cmov_b32 s[sgprLoopCounterL], 0                  // numIter=0 if gsuSimIdx != numIterPerWgRemainder
s_branch label_GSUC_TL_End
label_GSUC_TL:
s_lshr_b32 s79, s[sgprSizesSum], 10                // s79 = s[sgprSizesSum] / 1024
s_and_b32 s80, s[sgprGSU], 0xfff                   // Restore GSU
v_cvt_f32_u32 v64, s80                             // s78 = s79 / s80
v_rcp_iflag_f32 v64, v64                           // s78 = s79 / s80
v_mov_b32 v65, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v64, v65, v64                            // 2^32 / divisor
v_cvt_u32_f32 v64, v64                             // s78 = s79 / s80
v_mul_lo_u32 v65, v64, s80                         // refine 2^32 / divisor
v_sub_u32 v65, 0, v65                              // refine 2^32 / divisor
v_mul_hi_u32 v65, v64, v65                         // refine 2^32 / divisor
v_add_u32 v64, v64, v65                            // refine 2^32 / divisor
v_mul_hi_u32 v64, s79, v64                         // s78 = s79 / s80
v_mul_lo_u32 v65, v64, s80                         // s78 = s79 / s80
v_sub_u32 v65, s79, v65                            // s[sgprGSUSumIdx+1] = s79 % s80
v_cmpx_ge_u32 exec, v65, s80                       // remainder >= divisor?
v_add_u32 v64, 1, v64                              // quotient + 1
v_sub_u32 v65, v65, s80                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v65, s80                       // remainder >= divisor?
v_add_u32 v64, 1, v64                              // quotient + 1
v_sub_u32 v65, v65, s80                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s78, v64                       // quotient
v_readfirstlane_b32 s[sgprGSUSumIdx+1], v65        // remainder
s_sub_u32 s79, s80, 1                              // GSU-1
s_cmp_eq_u32 s78, 0                                // quotient == 0
s_cselect_b32 s78, s[sgprGSUSumIdx+1], s79         // lastWg = (quotient==0) ? numIterPerWgRemainder : GSU-1
s_cmp_lg_u32 s[sgprGSUSumIdx], s78                 // gsuSumIdx == lastWg
s_cmov_b32 s[sgprLoopCounterL], 0                  // numIter=0 if gsuSumIdx != lastWg
label_GSUC_TL_End:
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // numIterL == 0
s_mov_b32 s[sgprOrigLoopCounter], 0                // repurpose to count each localRead increment
s_cbranch_scc1 label_SkipTailLoopL                 // skip to end of tail loop b/c numIter==0

/* Tighten Srd{A,B}+2 for tail loop: -= (DepthU - roundUp(K_rem,1)) * bpe (* K-row stride when TLU=1) */
s_sub_u32 s78, 1024, s[sgprLoopCounterL]           // delta_K = DepthU - K_rem
s_lshl_b32 s79, s78, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdA+2], s[sgprSrdA+2], s79        // SrdA+2 -= delta_bytes (tail-loop tight)
s_lshl_b32 s79, s78, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdB+2], s[sgprSrdB+2], s79        // SrdB+2 -= delta_bytes (tail-loop tight)

/* Tighten Srd{MXSA,MXSB}+2 for tail loop: -= (DepthU - roundUp(K_rem,256)) * bpkE=1 (* K-row stride when TLU=1) */
s_add_u32 s78, s[sgprLoopCounterL], 255            // K_rem + (K_pad-1) for roundUp
s_and_b32 s78, s78, 0xffffff00                     // K_rem_aligned = roundUp(K_rem, 256)
s_sub_u32 s78, 1024, s78                           // delta_K = DepthU - K_rem_aligned (>= 0)
s_lshl_b32 s79, s78, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], s79  // SrdMXSA+2 -= delta_bytes (tail-loop tight)
s_lshl_b32 s79, s78, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdMXSB+2], s[sgprSrdMXSB+2], s79  // SrdMXSB+2 -= delta_bytes (tail-loop tight)
/* TAILLOOP */
v_and_b32 v23, 63, v[vgprSerial]                   // tail_kReg = Serial & 63 (Serial % 64)
v_lshrrev_b32 v23, 4, v23                          // tail_kReg >>= 4 (tail_kReg / 16)
v_lshlrev_b32 v40, 5, v23                          // laneK_0 = tail_kReg << 5 (tail_kReg * 32)
v_sub_i32 v41, s[sgprLoopCounterL], v40            // diff = rem - laneK_0 (shared across all subIterK)
/* TAILLOOP start */
/* partition=0 subIterK=0 */
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 nt lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1920
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2944
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 nt lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3840
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 nt lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4864
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 nt lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5760
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 nt lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6784
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 nt lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 7680
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:512 nt lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 8704
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:512 nt lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 9600
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:640 nt lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 10624
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:640 nt lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 11520
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:768 nt lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 12544
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:768 nt lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 13440
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:896 nt lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 14464
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:896 nt lds // grBaseId = 14, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1920
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2944
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3840
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4864
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 5760
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6784
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7680
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:512 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8704
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:512 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 9600
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:640 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 10624
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:640 lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11520
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:768 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12544
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:768 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 13440
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:896 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14464
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:896 lds // grBaseId = 14, i= 1
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
buffer_load_dwordx4 v17, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* partition=0 subIterK=1 */
ds_read_b128 v[24:27], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[32:35], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[36:39], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b32 v21, v15 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v22, v19 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v21, v14, v21                        // compact scale lane-byte selector
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_perm_b32 v22, v22, v22, v18                      // scaleMXSB[group0]: start-parity byte fix-up
v_cmp_lt_i32 s[78:79], v41, 1                      // mask: diff < 1 (laneK_0 >= rem)
v_cndmask_b32 v23, -1, 0, s[78:79]                 // mask = (diff < 1) ? 0 : -1
v_and_b32 v21, v21, v23                            // mask scale vgpr (reuse A/B mask, subIterK=0)
v_and_b32 v22, v22, v23                            // mask scale vgpr (reuse A/B mask, subIterK=0)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[32:39], acc[0:3], v21, v22 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_mov_b32 s77, 0x80                                // stage literal 128 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s77              // LoopCounter LE 128?
s_cbranch_scc1 label_SkipTailLoopL                 // early-exit tail after subIterK=0 (no valid K left)
/* partition=0 subIterK=2 */
ds_read_b128 v[24:27], v3 offset:2048              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:2048              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[32:35], v9 offset:2048              // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[36:39], v11 offset:2048             // SubtileB[0, 1] subIterK=0 read=1
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_mov_b32 s77, 0x81                                // stage literal 129 (non-inline)
v_cmp_lt_i32 s[78:79], v41, s77                    // mask: diff < 129 (laneK_1 >= rem)
v_cndmask_b32 v23, -1, 0, s[78:79]                 // mask = (diff < 129) ? 0 : -1
v_and_b32 v21, v21, v23                            // mask scale vgpr (reuse A/B mask, subIterK=1)
v_and_b32 v22, v22, v23                            // mask scale vgpr (reuse A/B mask, subIterK=1)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[32:39], acc[0:3], v21, v22 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_mov_b32 s77, 0x100                               // stage literal 256 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s77              // LoopCounter LE 256?
s_cbranch_scc1 label_SkipTailLoopL                 // early-exit tail after subIterK=1 (no valid K left)
/* partition=0 subIterK=3 */
ds_read_b128 v[24:27], v3 offset:4096              // SubtileA[0, 2] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:4096              // SubtileA[0, 2] subIterK=0 read=1
ds_read_b128 v[32:35], v9 offset:4096              // SubtileB[0, 2] subIterK=0 read=0
ds_read_b128 v[36:39], v11 offset:4096             // SubtileB[0, 2] subIterK=0 read=1
ds_read_b32 v21, v15 offset:256                    // scaleMXSA[group0,K=2]: load 4B from LDS
ds_read_b32 v22, v19 offset:256                    // scaleMXSB[group0,K=2]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v21, v14, v21                        // compact scale lane-byte selector
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_perm_b32 v22, v22, v22, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_mov_b32 s77, 0x101                               // stage literal 257 (non-inline)
v_cmp_lt_i32 s[78:79], v41, s77                    // mask: diff < 257 (laneK_2 >= rem)
v_cndmask_b32 v23, -1, 0, s[78:79]                 // mask = (diff < 257) ? 0 : -1
v_and_b32 v21, v21, v23                            // mask scale vgpr (reuse A/B mask, subIterK=2)
v_and_b32 v22, v22, v23                            // mask scale vgpr (reuse A/B mask, subIterK=2)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[32:39], acc[0:3], v21, v22 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=2] * B[0,K=2]
s_mov_b32 s77, 0x180                               // stage literal 384 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s77              // LoopCounter LE 384?
s_cbranch_scc1 label_SkipTailLoopL                 // early-exit tail after subIterK=2 (no valid K left)
/* partition=0 subIterK=4 */
ds_read_b128 v[24:27], v3 offset:6144              // SubtileA[0, 3] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:6144              // SubtileA[0, 3] subIterK=0 read=1
ds_read_b128 v[32:35], v9 offset:6144              // SubtileB[0, 3] subIterK=0 read=0
ds_read_b128 v[36:39], v11 offset:6144             // SubtileB[0, 3] subIterK=0 read=1
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_mov_b32 s77, 0x181                               // stage literal 385 (non-inline)
v_cmp_lt_i32 s[78:79], v41, s77                    // mask: diff < 385 (laneK_3 >= rem)
v_cndmask_b32 v23, -1, 0, s[78:79]                 // mask = (diff < 385) ? 0 : -1
v_and_b32 v21, v21, v23                            // mask scale vgpr (reuse A/B mask, subIterK=3)
v_and_b32 v22, v22, v23                            // mask scale vgpr (reuse A/B mask, subIterK=3)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[32:39], acc[0:3], v21, v22 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=3] * B[0,K=3]
s_mov_b32 s77, 0x200                               // stage literal 512 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s77              // LoopCounter LE 512?
s_cbranch_scc1 label_SkipTailLoopL                 // early-exit tail after subIterK=3 (no valid K left)
/* partition=0 subIterK=5 */
ds_read_b128 v[24:27], v3 offset:8192              // SubtileA[0, 4] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:8192              // SubtileA[0, 4] subIterK=0 read=1
ds_read_b128 v[32:35], v9 offset:8192              // SubtileB[0, 4] subIterK=0 read=0
ds_read_b128 v[36:39], v11 offset:8192             // SubtileB[0, 4] subIterK=0 read=1
ds_read_b32 v21, v15 offset:512                    // scaleMXSA[group0,K=4]: load 4B from LDS
ds_read_b32 v22, v19 offset:512                    // scaleMXSB[group0,K=4]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v21, v14, v21                        // compact scale lane-byte selector
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_perm_b32 v22, v22, v22, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_mov_b32 s77, 0x201                               // stage literal 513 (non-inline)
v_cmp_lt_i32 s[78:79], v41, s77                    // mask: diff < 513 (laneK_4 >= rem)
v_cndmask_b32 v23, -1, 0, s[78:79]                 // mask = (diff < 513) ? 0 : -1
v_and_b32 v21, v21, v23                            // mask scale vgpr (reuse A/B mask, subIterK=4)
v_and_b32 v22, v22, v23                            // mask scale vgpr (reuse A/B mask, subIterK=4)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[32:39], acc[0:3], v21, v22 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=4] * B[0,K=4]
s_mov_b32 s77, 0x280                               // stage literal 640 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s77              // LoopCounter LE 640?
s_cbranch_scc1 label_SkipTailLoopL                 // early-exit tail after subIterK=4 (no valid K left)
/* partition=0 subIterK=6 */
ds_read_b128 v[24:27], v3 offset:10240             // SubtileA[0, 5] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:10240             // SubtileA[0, 5] subIterK=0 read=1
ds_read_b128 v[32:35], v9 offset:10240             // SubtileB[0, 5] subIterK=0 read=0
ds_read_b128 v[36:39], v11 offset:10240            // SubtileB[0, 5] subIterK=0 read=1
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_mov_b32 s77, 0x281                               // stage literal 641 (non-inline)
v_cmp_lt_i32 s[78:79], v41, s77                    // mask: diff < 641 (laneK_5 >= rem)
v_cndmask_b32 v23, -1, 0, s[78:79]                 // mask = (diff < 641) ? 0 : -1
v_and_b32 v21, v21, v23                            // mask scale vgpr (reuse A/B mask, subIterK=5)
v_and_b32 v22, v22, v23                            // mask scale vgpr (reuse A/B mask, subIterK=5)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[32:39], acc[0:3], v21, v22 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=5] * B[0,K=5]
s_mov_b32 s77, 0x300                               // stage literal 768 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s77              // LoopCounter LE 768?
s_cbranch_scc1 label_SkipTailLoopL                 // early-exit tail after subIterK=5 (no valid K left)
/* partition=0 subIterK=7 */
ds_read_b128 v[24:27], v3 offset:12288             // SubtileA[0, 6] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:12288             // SubtileA[0, 6] subIterK=0 read=1
ds_read_b128 v[32:35], v9 offset:12288             // SubtileB[0, 6] subIterK=0 read=0
ds_read_b128 v[36:39], v11 offset:12288            // SubtileB[0, 6] subIterK=0 read=1
ds_read_b32 v21, v15 offset:768                    // scaleMXSA[group0,K=6]: load 4B from LDS
ds_read_b32 v22, v19 offset:768                    // scaleMXSB[group0,K=6]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_and_b32 v14, 3, v15
v_lshlrev_b32 v14, 3, v14
v_lshrrev_b32 v21, v14, v21                        // compact scale lane-byte selector
v_lshrrev_b32 v22, v14, v22                        // compact scale lane-byte selector
v_perm_b32 v22, v22, v22, v18                      // scaleMXSB[group0]: start-parity byte fix-up
s_mov_b32 s77, 0x301                               // stage literal 769 (non-inline)
v_cmp_lt_i32 s[78:79], v41, s77                    // mask: diff < 769 (laneK_6 >= rem)
v_cndmask_b32 v23, -1, 0, s[78:79]                 // mask = (diff < 769) ? 0 : -1
v_and_b32 v21, v21, v23                            // mask scale vgpr (reuse A/B mask, subIterK=6)
v_and_b32 v22, v22, v23                            // mask scale vgpr (reuse A/B mask, subIterK=6)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[32:39], acc[0:3], v21, v22 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=6] * B[0,K=6]
s_mov_b32 s77, 0x380                               // stage literal 896 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s77              // LoopCounter LE 896?
s_cbranch_scc1 label_SkipTailLoopL                 // early-exit tail after subIterK=6 (no valid K left)
/* partition=0 subIterK=8 */
ds_read_b128 v[24:27], v3 offset:14336             // SubtileA[0, 7] subIterK=0 read=0
ds_read_b128 v[28:31], v5 offset:14336             // SubtileA[0, 7] subIterK=0 read=1
ds_read_b128 v[32:35], v9 offset:14336             // SubtileB[0, 7] subIterK=0 read=0
ds_read_b128 v[36:39], v11 offset:14336            // SubtileB[0, 7] subIterK=0 read=1
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_mov_b32 s77, 0x381                               // stage literal 897 (non-inline)
v_cmp_lt_i32 s[78:79], v41, s77                    // mask: diff < 897 (laneK_7 >= rem)
v_cndmask_b32 v23, -1, 0, s[78:79]                 // mask = (diff < 897) ? 0 : -1
v_and_b32 v21, v21, v23                            // mask scale vgpr (reuse A/B mask, subIterK=7)
v_and_b32 v22, v22, v23                            // mask scale vgpr (reuse A/B mask, subIterK=7)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[24:31], v[32:39], acc[0:3], v21, v22 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=7] * B[0,K=7]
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
.set sgprScaleStartParityMXSA, UNDEF
.set sgprScaleStartParityMXSB, UNDEF
.set sgprSubtileMGuard, 47
.set sgprSubtileNGuard, 48
/*  ===============================================================  */
/*  =================== Start of post-loop code ===================  */
/*  ===============================================================  */
/* ValuC range: [4-8),  */
.set vgprValuC, 4
label_Summation_End_0:
s_cmp_eq_u32 s[sgprArgType], 0
s_cbranch_scc0 label_MxoptLeanGeneric
s_cmp_eq_u32 s[sgprGSU], 1
s_cbranch_scc0 label_MxoptLeanGeneric
s_cmp_eq_u32 s[sgprAlpha], 1065353216
s_cbranch_scc0 label_MxoptLeanGeneric
s_cmp_eq_u32 s[sgprBeta], 0
s_cbranch_scc0 label_MxoptLeanGeneric
s_and_b32 s48, s[sgprSizeI], 15
s_cmp_eq_u32 s48, 0
s_cbranch_scc0 label_MxoptLeanGeneric
s_cmp_eq_u32 s[sgprSizeJ], 32
s_cbranch_scc0 label_MxoptLeanGeneric
s_cmp_eq_u32 s[sgprSizeK], 1
s_cbranch_scc0 label_MxoptLeanGeneric
s_load_dwordx4 s[48:51], s[sgprKernArgAddress:sgprKernArgAddress+1], 136
s_load_dword s56, s[sgprKernArgAddress:sgprKernArgAddress+1], 168
v_and_b32 v4, 15, v[vgprSerial]
s_lshl_b32 s57, s[sgprWorkGroup1], 4
v_add_u32 v4, s57, v4
v_mul_lo_u32 v4, s[sgprStrideD1J], v4
v_lshrrev_b32 v5, 4, v[vgprSerial]
v_lshlrev_b32 v5, 2, v5
s_lshl_b32 s57, s[sgprWorkGroup0], 4
v_add_u32 v5, s57, v5
v_add_lshl_u32 v4, v4, v5, 1
v_accvgpr_read_b32 v20, acc0
v_accvgpr_read_b32 v21, acc1
v_accvgpr_read_b32 v22, acc2
v_accvgpr_read_b32 v23, acc3
s_waitcnt lgkmcnt(0)
s_cmp_eq_u64 s[48:49], 0
s_cbranch_scc0 label_MxoptLeanGeneric
s_cmp_eq_u64 s[50:51], 0
s_cbranch_scc0 label_MxoptLeanGeneric
s_cmp_eq_u32 s56, 0
s_cbranch_scc0 label_MxoptLeanGeneric
s_mov_b64 s[52:53], s[sgprAddressD:sgprAddressD+1]
s_mov_b32 s54, 2147483647
s_mov_b32 s55, 131072
v_cvt_pk_bf16_f32 v12, v20, v21
v_cvt_pk_bf16_f32 v13, v22, v23
s_nop 0
buffer_store_dwordx2 v[12:13], v4, s[52:55], 0 offen offset:0
s_endpgm
label_MxoptLeanGeneric:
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
.set sgprGlobalReadIncsMXSA, UNDEF
.set sgprGlobalReadIncsB, UNDEF
.set sgprSrdA, UNDEF
.set sgprSrdB, UNDEF
.set sgprSrdMXSA, UNDEF
.set sgprSrdMXSB, UNDEF
.set sgprGlobalReadIncsMXSB, UNDEF
/* load store sgprs */
.set sgprAddressScaleA, 20
.set sgprAddressScaleB, 22
.set sgprAddressScaleAlphaVec, 24
.set sgprAddressBias, 26
.set sgprBiasType, 28
.set sgprBiasStride, 29
.set sgpractivationAlpha, 30
.set sgpractivationBeta, 31
.set sgprActivationType, 32
s_and_b32 s11, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s11, 1                                // GSU == 1 ?
s_cbranch_scc0 label_GSU_2                         // branch if GSU != 1
/* Check if custom structure pointer is null */
s_and_b32 s11, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s11, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalEpilogueStruct    // branch if ArgType == 2
s_load_dwordx8 s[20:27], s[sgprKernArgAddress:sgprKernArgAddress+1], 120 // 120
s_load_dwordx4 s[28:31], s[sgprKernArgAddress:sgprKernArgAddress+1], 152 // 152
s_load_dword s32, s[sgprKernArgAddress:sgprKernArgAddress+1], 168 // 168
s_branch label_LoadExternalEpilogueStructEnd
label_LoadExternalEpilogueStruct:
s_load_dwordx4 s[20:23], s[sgprKernArgAddress:sgprKernArgAddress+1], 144 // 144
s_load_dwordx4 s[24:27], s[sgprKernArgAddress:sgprKernArgAddress+1], 176 // 176
s_load_dwordx2 s[28:29], s[sgprKernArgAddress:sgprKernArgAddress+1], 192 // 192
s_load_dwordx2 s[30:31], s[sgprKernArgAddress:sgprKernArgAddress+1], 216 // 216
s_load_dword s32, s[sgprKernArgAddress:sgprKernArgAddress+1], 224 // 224
label_LoadExternalEpilogueStructEnd:
label_GSU_2:
.set sgprSrdC, 56
.set sgprSrdD, 52
.set sgprSrdScaleAlphaVec, 60
.set sgprSrdBias, 64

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


s_mul_i32 s70, MT1, s[sgprWorkGroup1]              // <- wg1*MT1
s_and_b32 s69, s[sgprGSU], 0xfff                   // Restore GSU
s_mul_hi_u32 s69, s70, s[sgprStrideC1J]            // ScaleC s70 by Stride
s_mul_i32 s68, s70, s[sgprStrideC1J]               // ScaleC s70 by Stride
s_lshl_b64 s[68:69], s[68:69], s[sgprGSULog2BpeC]  // scale by bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s68        // add lo to SRD
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s69       // add hi to SRD
s_and_b32 s69, s[sgprGSU], 0xfff                   // Restore GSU
s_mul_hi_u32 s69, s70, s[sgprStrideD1J]            // ScaleD s70 by Stride
s_mul_i32 s68, s70, s[sgprStrideD1J]               // ScaleD s70 by Stride
s_lshl_b64 s[68:69], s[68:69], s[sgprGSULog2BpeD]  // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s68        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s69       // add hi to SRD

s_and_b32 s69, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s69, 1                                // GSU == 1 ?
s_cbranch_scc0 label_StridedBatchedGemmLoadC
s_and_b32 s11, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s11, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc1 label_GeneralBatchedGemmLoadC
label_StridedBatchedGemmLoadC:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s69, s[sgprWorkGroup2], s[sgprStrideCK] // ScaleC s[sgprWorkGroup2] by Stride
s_mul_i32 s68, s[sgprWorkGroup2], s[sgprStrideCK]  // ScaleC s[sgprWorkGroup2] by Stride
s_lshl_b64 s[68:69], s[68:69], s[sgprGSULog2BpeC]  // scale by bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s68        // add lo to SRD
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s69       // add hi to SRD
s_branch label_GeneralBatchedGemmLoadC_End
label_GeneralBatchedGemmLoadC:  /// Computing the Batch Matrix's base address for General Batched GEMM
s_mul_i32 s68, 8, s[sgprWorkGroup2]                // Compute stride in bytes into Pointer Array
s_add_u32 s68, s68, s[sgprAddressC+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s69, s[sgprAddressC+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[68:69], s[68:69], 0               // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for the Matrix Address Load from the Pointer Array
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s68        // Offsetting within the Batch Matrix [Lower half of address]
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s69       // Offsetting within the Batch Matrix [Higher half of address]
s_load_dwordx2 s[68:69], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xb4 // Load batchOffsetC from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s68        // Add matrix address to SRD (low)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], s69       // Add matrix address to SRD (high)
label_GeneralBatchedGemmLoadC_End:  /// End of label GeneralBatchedGemmLoadC
s_and_b32 s69, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s69, 1                                // GSU == 1 ?
s_cbranch_scc0 label_StridedBatchedGemmLoadD
s_and_b32 s11, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s11, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc1 label_GeneralBatchedGemmLoadD
label_StridedBatchedGemmLoadD:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s69, s[sgprWorkGroup2], s[sgprStrideDK] // ScaleD s[sgprWorkGroup2] by Stride
s_mul_i32 s68, s[sgprWorkGroup2], s[sgprStrideDK]  // ScaleD s[sgprWorkGroup2] by Stride
s_lshl_b64 s[68:69], s[68:69], s[sgprGSULog2BpeD]  // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s68        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s69       // add hi to SRD
s_branch label_GeneralBatchedGemmLoadD_End
label_GeneralBatchedGemmLoadD:  /// Computing the Batch Matrix's base address for General Batched GEMM
s_mul_i32 s68, 8, s[sgprWorkGroup2]                // Compute stride in bytes into Pointer Array
s_add_u32 s68, s68, s[sgprAddressD+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s69, s[sgprAddressD+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[68:69], s[68:69], 0               // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for the Matrix Address Load from the Pointer Array
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s68        // Offsetting within the Batch Matrix [Lower half of address]
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s69       // Offsetting within the Batch Matrix [Higher half of address]
s_load_dwordx2 s[68:69], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xac // Load batchOffsetD from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s68        // Add matrix address to SRD (low)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s69       // Add matrix address to SRD (high)
label_GeneralBatchedGemmLoadD_End:  /// End of label GeneralBatchedGemmLoadD

s_and_b32 s11, s[sgprGSU], 0xfff                   // Restore GSU
s_cmp_eq_u32 s11, 1                                // GSU == 1 ?
s_cbranch_scc1 label_GSU_3                         // branch if GSU == 1
// GSU Output Buffer offset: Free0 + (Free1-1)*StrideC1J + (Free2-1)*StrideCK * GSUIdx * bpe%s
s_mul_hi_u32 s69, s[sgprSizesFree+0], s[sgprGSUSumIdx] // Free0
s_mul_i32 s68, s[sgprSizesFree+0], s[sgprGSUSumIdx] // Free0
s_sub_u32 s70, s[sgprSizesFree+1], 1               // Free1
s_mul_i32 s70, s70, s[sgprGSUSumIdx]               // Free1
s_mul_hi_u32 s71, s70, s[sgprStrideC1J]            // Free1
s_mul_i32 s70, s70, s[sgprStrideC1J]               // Free1
s_add_u32 s68, s68, s70                            // Free1
s_addc_u32 s69, s69, s71                           // Free1
s_sub_u32 s70, s[sgprSizesFree+2], 1               // Free2
s_mul_i32 s70, s70, s[sgprGSUSumIdx]               // Free2
s_mul_hi_u32 s71, s70, s[sgprStrideCK]             // Free2
s_mul_i32 s70, s70, s[sgprStrideCK]                // Free2
s_add_u32 s68, s68, s70                            // Free2
s_addc_u32 s69, s69, s71                           // Free2
s_lshl_b64 s[68:69], s[68:69], 2                   // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s68        // add lo GSU offset to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s69       // add hi GSU offset to SRD
label_GSU_3:
.set sgprGSULog2BpeC, UNDEF
.set sgprAddressC, UNDEF

/* not-LocalSplitU: global write indices */
/* computeStoreVgprs */
v_lshrrev_b32 v6, 6, v[vgprSerial]                 // 6 = Serial / 64
v_lshrrev_b32 v7, 0, v6                            // 7 = 6 / 1
v_lshlrev_b32 v2, 4, v7                            // wave coordination offset 1
v_and_b32 v7, 15, v[vgprSerial]                    // v7 = v[vgprSerial] % 16
v_add_lshl_u32 v2, v7, v2, 0                       // coordination 1 = vwB *(wave_id1 + tid1)
v_mul_lo_u32 v3, v2, s[sgprStrideC1J]              //  offset 1
v_mul_lo_u32 v5, v2, s[sgprStrideD1J]              //  offset 1
v_and_b32 v7, 0, v6                                // v7 = v6 % 1
v_lshlrev_b32 v7, 4, v7                            // wave coordination offset 0
v_and_b32 v1, 63, v[vgprSerial]                    // v1 = v[vgprSerial] % 64
v_lshrrev_b32 v1, 4, v1                            // 1 = 1 / 16
v_lshlrev_b32 v1, 2, v1                            // thread0 * continuous_output
v_add_lshl_u32 v1, v7, v1, 0                       // coordination 0 = vwA *(wave_id0 + tid0)
s_mul_i32 s8, 16, s[sgprWorkGroup0]                // wgp0 * MT0
v_add_u32 v1, s8, v1                               // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
s_mul_i32 s8, 16, s[sgprWorkGroup1]                // wgp1 * MT1
v_add_u32 v2, s8, v2                               // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1

/******************************************/
/* Global Write Elements                  */
/******************************************/
s_waitcnt lgkmcnt(0)                               // wait for 52 bytes of kern args.
s_and_b32 s8, s[sgprGSU], 0xfff                    // Restore GSU
s_cmp_eq_u32 s8, 1                                 // GSU == 1 ?
s_cbranch_scc1 label_GSU_4                         // branch if GSU == 1
.set sgprAddressScaleA, UNDEF
.set sgprAddressScaleB, UNDEF
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprSrdScaleAlphaVec, UNDEF
label_GW_B0_MB:
label_GW_B0_FD0_MB:

/* Edge/NonEdge store path check (M): Size % 16 > 0 -> Edge store; else -> NonEdge store */
s_and_b32 s20, 15, s[sgprSizeI]                    // s20 = s[sgprSizeI] % 16
s_add_u32 s21, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s21                // wg0 >= nwg0-1 ?
s_cselect_b32 s20, s20, 0                          // set rem
s_cmpk_gt_u32 s20, 0                               // rem > 0
s_cbranch_scc1 label_GW_B0_FD0_VW4_MB_Else         // jump if edges required

/* Edge/NonEdge store path check (N (isSize1)): Size % 16 > 0 -> Edge store; else -> NonEdge store */
s_and_b32 s20, 15, s[sgprSizeJ]                    // s20 = s[sgprSizeJ] % 16
s_add_u32 s21, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s21                // wg1 >= nwg1-1
s_cselect_b32 s20, s20, 0                          // set rem
s_cmpk_gt_u32 s20, 0                               // rem > 0
s_cbranch_scc1 label_GW_B0_FD0_VW4_MB_Then         // jump if edges required
label_GW_B0_FD0_VW4_MB_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=1 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v9, v5, v1, 2                       // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */

/* apply mask, calc new C and issue writes */
buffer_store_dwordx4 v[20:23], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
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
.set sgprSrdScaleAlphaVec, 60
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
s_mul_i32 s12, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v10, s12, v[vgprSerial]                  // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x4, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s12, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v8, s12, v10                             // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v8, 0x2, v8                          // Global bias address scaled by BPE
v_lshlrev_b32 v9, 0x2, v10                         // Global scaleAlpha address scaled by BPE
s_mul_i32 s12, 16, s[sgprWorkGroup1]               // wgp1 * MT1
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
s_mul_i32 s12, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v10, s12, v[vgprSerial]                  // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x2, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s12, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v8, s12, v10                             // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v8, 0x1, v8                          // Global bias address scaled by BPE
v_lshlrev_b32 v9, 0x2, v10                         // Global scaleAlpha address scaled by BPE
s_mul_i32 s12, 16, s[sgprWorkGroup1]               // wgp1 * MT1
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
s_and_b32 s20, 15, s[sgprSizeI]                    // s20 = s[sgprSizeI] % 16
s_add_u32 s21, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s21                // wg0 >= nwg0-1 ?
s_cselect_b32 s20, s20, 0                          // myRem = last WG ? rem : 0
s_and_b32 s20, s20, 7                              // myRem % 8 (subtile alignment check)
s_cmpk_gt_u32 s20, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B0_FD0_VW4_GSU1_Else       // jump to edge if not subtile-aligned

/* Edge/NonEdge store path check (N (isSize1)): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s20, 15, s[sgprSizeJ]                    // s20 = s[sgprSizeJ] % 16
s_add_u32 s21, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s21                // wg1 >= nwg1-1 ?
s_cselect_b32 s20, s20, 0                          // myRem = last WG ? rem : 0
s_and_b32 s20, s20, 0                              // myRem % 1 (subtile alignment check)
s_cmpk_gt_u32 s20, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B0_FD0_VW4_GSU1_Then       // jump to edge if not subtile-aligned
label_GW_B0_FD0_VW4_GSU1_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=1 */

/* UseSubtileImpl NonEdge guards: numValidD1Steps (MatrixInstM=16) and numValid16NBlocks */
v_readfirstlane_b32 s8, v[vgprSerial]              // lane 0 serial of this wave
s_lshr_b32 s8, s8, 6                               // waveId = serial >> 6
s_and_b32 s8, s8, 0                                // waveIdM = waveId & (numWavesM-1=0)
/* M-guard: numValidD1Steps = min(ceil(max(validM-waveBase,0)/16), MIWaveTile[0]=1) */
s_mul_i32 s[sgprSubtileMGuard], s[sgprWorkGroup0], 16 // WG0 * MT0
s_mul_i32 s8, s8, 16                               // waveBase = waveIdM * waveGroupM(16)
s_add_u32 s8, s8, s[sgprSubtileMGuard]             // totalMOffset = waveBase + WG0*MT0
s_sub_u32 s[sgprSubtileMGuard], s[sgprSizeI], s8   // validM_wave = SizeI - totalMOffset; SCC=1 if OOB
s_cselect_b32 s[sgprSubtileMGuard], 0, s[sgprSubtileMGuard] // remainder = 0 if OOB
s_min_u32 s8, s[sgprSubtileMGuard], 16             // validM_wave = min(remainder, waveGroupM=16) (precomputed for exec mask)
s_add_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 15 // ceil: remainder + (16-1)
s_lshr_b32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 4 // numValidD1Steps = ceil(remainder / 16)
s_min_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 1 // clamp to MIWaveTile[0]=1
/* N-guard: numValid16NBlocks = min(max(validN-waveBaseN,0), waveSpanN=16) >> 4 */
s_mul_i32 s[sgprSubtileNGuard], s[sgprWorkGroup1], 16 // WG1 * MT1
s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], s[sgprSubtileNGuard] // validN = SizeJ - WG1*MT1
s_sub_u32 s11, s[sgprSubtileNGuard], 16            // validN_wave - waveSpanN; SCC=1 if validN_wave < waveSpanN
s_cselect_b32 s[sgprSubtileNGuard], s[sgprSubtileNGuard], 16 // min(validN_wave, waveSpanN)
/* SubtileStoreAlign8: SubtileNGuard stores clamped (not >>4) for arbitrary N mask */
s_cmpk_eq_u32 s[sgprActivationType], 0             // activationType == 0
s_cbranch_scc1 label_Activation_None_5             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_Activation_Gelu_5             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_Activation_Relu_5             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_Activation_Sigmoid_5          // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_Activation_Silu_5             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_Activation_Clamp_5            // Branch if true
label_Activation_None_5:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_6      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_6  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_6               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_6:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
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
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_6:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end_6:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_5
label_Activation_Gelu_5:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+20]          // k1 * x
v_fma_f32 v6, v[vgprValuC+20], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+20], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+20], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+20], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+21]          // k1 * x
v_fma_f32 v6, v[vgprValuC+21], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+21], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+21], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+21], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+22]          // k1 * x
v_fma_f32 v6, v[vgprValuC+22], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+22], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+22], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+22], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+23]          // k1 * x
v_fma_f32 v6, v[vgprValuC+23], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+23], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+23], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+23], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_7      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_7  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_7               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_7:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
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
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_7:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end_7:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_5
label_Activation_Relu_5:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_max_f32 v[vgprValuC+20], v[vgprValuC+20], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+21], v[vgprValuC+21], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+22], v[vgprValuC+22], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+23], v[vgprValuC+23], 0      // x = max(0, x)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_8      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_8  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_8               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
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
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_8:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end_8:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_5
label_Activation_Sigmoid_5:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_mul_f32 v[vgprValuC+20], 0xbfb8aa3b, v[vgprValuC+20] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+20], v[vgprValuC+20]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+20], 1.0, v[vgprValuC+20]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+20], v[vgprValuC+20]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+21], 0xbfb8aa3b, v[vgprValuC+21] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+21], v[vgprValuC+21]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+21], 1.0, v[vgprValuC+21]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+21], v[vgprValuC+21]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+22], 0xbfb8aa3b, v[vgprValuC+22] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+22], v[vgprValuC+22]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+22], 1.0, v[vgprValuC+22]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+22], v[vgprValuC+22]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+23], 0xbfb8aa3b, v[vgprValuC+23] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+23], v[vgprValuC+23]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+23], 1.0, v[vgprValuC+23]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+23], v[vgprValuC+23]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_9      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_9  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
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
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_9:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end_9:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_5
label_Activation_Silu_5:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+20] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+20], v[vgprValuC+20], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+21] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+21], v[vgprValuC+21], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+22] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+22], v[vgprValuC+22], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+23] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+23], v[vgprValuC+23], v6     // x / (1 + exp(-x))
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_10     // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_10 // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_10              // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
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
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_10:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end_10:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_5
label_Activation_Clamp_5:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_min_f32 v[vgprValuC+20], s[sgpractivationBeta], v[vgprValuC+20] // min(x, beta)
v_max_f32 v[vgprValuC+20], s[sgpractivationAlpha], v[vgprValuC+20] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+21], s[sgpractivationBeta], v[vgprValuC+21] // min(x, beta)
v_max_f32 v[vgprValuC+21], s[sgpractivationAlpha], v[vgprValuC+21] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+22], s[sgpractivationBeta], v[vgprValuC+22] // min(x, beta)
v_max_f32 v[vgprValuC+22], s[sgpractivationAlpha], v[vgprValuC+22] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+23], s[sgpractivationBeta], v[vgprValuC+23] // min(x, beta)
v_max_f32 v[vgprValuC+23], s[sgpractivationAlpha], v[vgprValuC+23] // max(alpha, min(x, beta))
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_11     // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_11 // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_11              // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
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
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_11:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end_11:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_5:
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
s_and_b32 s20, 15, s[sgprSizeI]                    // s20 = s[sgprSizeI] % 16
s_add_u32 s21, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s21                // wg0 >= nwg0-1 ?
s_cselect_b32 s20, s20, 0                          // myRem = last WG ? rem : 0
s_and_b32 s20, s20, 7                              // myRem % 8 (subtile alignment check)
s_cmpk_gt_u32 s20, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B1_FD0_VW4_GSU1_Else       // jump to edge if not subtile-aligned

/* Edge/NonEdge store path check (N (isSize1)): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s20, 15, s[sgprSizeJ]                    // s20 = s[sgprSizeJ] % 16
s_add_u32 s21, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s21                // wg1 >= nwg1-1 ?
s_cselect_b32 s20, s20, 0                          // myRem = last WG ? rem : 0
s_and_b32 s20, s20, 0                              // myRem % 1 (subtile alignment check)
s_cmpk_gt_u32 s20, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B1_FD0_VW4_GSU1_Then       // jump to edge if not subtile-aligned
label_GW_B1_FD0_VW4_GSU1_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=1 */

/* UseSubtileImpl NonEdge guards: numValidD1Steps (MatrixInstM=16) and numValid16NBlocks */
v_readfirstlane_b32 s8, v[vgprSerial]              // lane 0 serial of this wave
s_lshr_b32 s8, s8, 6                               // waveId = serial >> 6
s_and_b32 s8, s8, 0                                // waveIdM = waveId & (numWavesM-1=0)
/* M-guard: numValidD1Steps = min(ceil(max(validM-waveBase,0)/16), MIWaveTile[0]=1) */
s_mul_i32 s[sgprSubtileMGuard], s[sgprWorkGroup0], 16 // WG0 * MT0
s_mul_i32 s8, s8, 16                               // waveBase = waveIdM * waveGroupM(16)
s_add_u32 s8, s8, s[sgprSubtileMGuard]             // totalMOffset = waveBase + WG0*MT0
s_sub_u32 s[sgprSubtileMGuard], s[sgprSizeI], s8   // validM_wave = SizeI - totalMOffset; SCC=1 if OOB
s_cselect_b32 s[sgprSubtileMGuard], 0, s[sgprSubtileMGuard] // remainder = 0 if OOB
s_min_u32 s8, s[sgprSubtileMGuard], 16             // validM_wave = min(remainder, waveGroupM=16) (precomputed for exec mask)
s_add_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 15 // ceil: remainder + (16-1)
s_lshr_b32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 4 // numValidD1Steps = ceil(remainder / 16)
s_min_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 1 // clamp to MIWaveTile[0]=1
/* N-guard: numValid16NBlocks = min(max(validN-waveBaseN,0), waveSpanN=16) >> 4 */
s_mul_i32 s[sgprSubtileNGuard], s[sgprWorkGroup1], 16 // WG1 * MT1
s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], s[sgprSubtileNGuard] // validN = SizeJ - WG1*MT1
s_sub_u32 s11, s[sgprSubtileNGuard], 16            // validN_wave - waveSpanN; SCC=1 if validN_wave < waveSpanN
s_cselect_b32 s[sgprSubtileNGuard], s[sgprSubtileNGuard], 16 // min(validN_wave, waveSpanN)
/* SubtileStoreAlign8: SubtileNGuard stores clamped (not >>4) for arbitrary N mask */
s_cmpk_eq_u32 s[sgprActivationType], 0             // activationType == 0
s_cbranch_scc1 label_Activation_None_Beta_2        // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_Activation_Gelu_Beta_2        // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_Activation_Relu_Beta_2        // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_Activation_Sigmoid_Beta_2     // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_Activation_Silu_Beta_2        // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_Activation_Clamp_Beta_2       // Branch if true
label_Activation_None_Beta_2:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt 0                                        // vlcnt(0) = 1 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end        // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end    // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done                 // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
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
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_2
label_Activation_Gelu_Beta_2:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt 0                                        // vlcnt(0) = 1 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+20]          // k1 * x
v_fma_f32 v6, v[vgprValuC+20], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+20], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+20], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+20], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+21]          // k1 * x
v_fma_f32 v6, v[vgprValuC+21], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+21], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+21], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+21], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+22]          // k1 * x
v_fma_f32 v6, v[vgprValuC+22], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+22], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+22], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+22], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+23]          // k1 * x
v_fma_f32 v6, v[vgprValuC+23], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+23], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+23], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+23], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_1      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_1  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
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
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_1:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end_1:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_2
label_Activation_Relu_Beta_2:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt 0                                        // vlcnt(0) = 1 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_max_f32 v[vgprValuC+20], v[vgprValuC+20], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+21], v[vgprValuC+21], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+22], v[vgprValuC+22], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+23], v[vgprValuC+23], 0      // x = max(0, x)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_2      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_2  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_2               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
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
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_2:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end_2:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_2
label_Activation_Sigmoid_Beta_2:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt 0                                        // vlcnt(0) = 1 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_mul_f32 v[vgprValuC+20], 0xbfb8aa3b, v[vgprValuC+20] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+20], v[vgprValuC+20]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+20], 1.0, v[vgprValuC+20]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+20], v[vgprValuC+20]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+21], 0xbfb8aa3b, v[vgprValuC+21] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+21], v[vgprValuC+21]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+21], 1.0, v[vgprValuC+21]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+21], v[vgprValuC+21]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+22], 0xbfb8aa3b, v[vgprValuC+22] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+22], v[vgprValuC+22]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+22], 1.0, v[vgprValuC+22]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+22], v[vgprValuC+22]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+23], 0xbfb8aa3b, v[vgprValuC+23] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+23], v[vgprValuC+23]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+23], 1.0, v[vgprValuC+23]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+23], v[vgprValuC+23]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_3      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_3  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_3               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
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
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_3:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end_3:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_2
label_Activation_Silu_Beta_2:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt 0                                        // vlcnt(0) = 1 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+20] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+20], v[vgprValuC+20], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+21] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+21], v[vgprValuC+21], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+22] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+22], v[vgprValuC+22], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+23] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+23], v[vgprValuC+23], v6     // x / (1 + exp(-x))
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_4  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_4               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_4:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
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
s_mov_b64 exec, s[20:21]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_4:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end_4:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_2
label_Activation_Clamp_Beta_2:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s20
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v20 offset:0                // load Bias
ds_read_b128 v[32:35], v20 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

/* 16bit dwordx4 UseSubtileImpl: compute ds_permute partner-lane address */
v_and_b32 v12, 63, v[vgprSerial]                   // lane_id & (WS-1)
v_and_b32 v16, 63, v[vgprSerial]                   // copy of lane_id
v_permlane32_swap_b32 v12, v12                     // lane XOR 32 swap
s_nop 0                                            // delay after v_permlane32_swap
v_permlane16_swap_b32 v12, v12                     // lane XOR 16 swap
s_mov_b32 s12, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s13, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[12:13]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt 0                                        // vlcnt(0) = 1 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_min_f32 v[vgprValuC+20], s[sgpractivationBeta], v[vgprValuC+20] // min(x, beta)
v_max_f32 v[vgprValuC+20], s[sgpractivationAlpha], v[vgprValuC+20] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+21], s[sgpractivationBeta], v[vgprValuC+21] // min(x, beta)
v_max_f32 v[vgprValuC+21], s[sgpractivationAlpha], v[vgprValuC+21] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+22], s[sgpractivationBeta], v[vgprValuC+22] // min(x, beta)
v_max_f32 v[vgprValuC+22], s[sgpractivationAlpha], v[vgprValuC+22] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+23], s[sgpractivationBeta], v[vgprValuC+23] // min(x, beta)
v_max_f32 v[vgprValuC+23], s[sgpractivationAlpha], v[vgprValuC+23] // max(alpha, min(x, beta))
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_5      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N0_end_5  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s20, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s20                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[20:21], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_5               // interior M block -> mask stays -1
s_lshl_b32 s22, s8, 2                              // validM_wave * 4
s_sub_u32 s22, 64, s22                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[20:21], -1, s22                       // M mask = -1 >> shiftAmt
label_align8_m_done_5:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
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
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_5:  /// end of N group blockIdxN=0 (M cbranch target)
label_subtile_all_stores_end_5:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_Beta_2:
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

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=1 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v17, v5, v1, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v17, v8, v17, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v17, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v17, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v17, v8, v17, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v17, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v17, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v17, v8, v17, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v17, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v17, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v17, v8, v17, s[24:25]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v17, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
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

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=1 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v9, v5, v1, 2                       // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v9, v8, v9, s[24:25]                 // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */

/* apply mask, calc new C and issue writes */
buffer_store_dwordx4 v[20:23], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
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

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=1 */
s_cmpk_eq_u32 s[sgprActivationType], 0             // activationType == 0
s_cbranch_scc1 label_Activation_None_Beta          // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_Activation_Gelu_Beta          // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_Activation_Relu_Beta          // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_Activation_Sigmoid_Beta       // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_Activation_Silu_Beta          // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_Activation_Clamp_Beta         // Branch if true
label_Activation_None_Beta:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta
label_Activation_Gelu_Beta:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+7]           // k1 * x
v_fma_f32 v6, v[vgprValuC+7], v6, 1.0              // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+7], 0.5, v6                  // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+7]           // k1 * x
v_fma_f32 v6, v[vgprValuC+7], v6, 1.0              // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+7], 0.5, v6                  // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+7]           // k1 * x
v_fma_f32 v6, v[vgprValuC+7], v6, 1.0              // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+7], 0.5, v6                  // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+7]           // k1 * x
v_fma_f32 v6, v[vgprValuC+7], v6, 1.0              // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+7], 0.5, v6                  // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta
label_Activation_Relu_Beta:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta
label_Activation_Sigmoid_Beta:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta
label_Activation_Silu_Beta:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta
label_Activation_Clamp_Beta:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v22, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDC clip if OOB. offset
buffer_load_short_d16 v19, v22, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s20
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v19 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_Beta:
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

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=1 */
s_cmpk_eq_u32 s[sgprActivationType], 0             // activationType == 0
s_cbranch_scc1 label_Activation_None_Beta_1        // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_Activation_Gelu_Beta_1        // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_Activation_Relu_Beta_1        // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_Activation_Sigmoid_Beta_1     // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_Activation_Silu_Beta_1        // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_Activation_Clamp_Beta_1       // Branch if true
label_Activation_None_Beta_1:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[24:25], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_1
label_Activation_Gelu_Beta_1:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[24:25], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+16]          // k1 * x
v_fma_f32 v6, v[vgprValuC+16], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+16], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+16], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+16], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+17]          // k1 * x
v_fma_f32 v6, v[vgprValuC+17], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+17], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+17], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+17], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+18]          // k1 * x
v_fma_f32 v6, v[vgprValuC+18], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+18], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+18], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+18], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+19]          // k1 * x
v_fma_f32 v6, v[vgprValuC+19], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+19], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+19], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+19], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_1
label_Activation_Relu_Beta_1:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[24:25], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_max_f32 v[vgprValuC+16], v[vgprValuC+16], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+17], v[vgprValuC+17], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+18], v[vgprValuC+18], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+19], v[vgprValuC+19], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_1
label_Activation_Sigmoid_Beta_1:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[24:25], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_mul_f32 v[vgprValuC+16], 0xbfb8aa3b, v[vgprValuC+16] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+16], v[vgprValuC+16]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+16], 1.0, v[vgprValuC+16]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+16], v[vgprValuC+16]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+17], 0xbfb8aa3b, v[vgprValuC+17] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+17], v[vgprValuC+17]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+17], 1.0, v[vgprValuC+17]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+17], v[vgprValuC+17]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+18], 0xbfb8aa3b, v[vgprValuC+18] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+18], v[vgprValuC+18]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+18], 1.0, v[vgprValuC+18]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+18], v[vgprValuC+18]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+19], 0xbfb8aa3b, v[vgprValuC+19] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+19], v[vgprValuC+19]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+19], 1.0, v[vgprValuC+19]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+19], v[vgprValuC+19]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_1
label_Activation_Silu_Beta_1:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[24:25], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+16] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+16], v[vgprValuC+16], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+17] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+17], v[vgprValuC+17], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+18] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+18], v[vgprValuC+18], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+19] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+19], v[vgprValuC+19], v6     // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_1
label_Activation_Clamp_Beta_1:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[24:25], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v24 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_min_f32 v[vgprValuC+16], s[sgpractivationBeta], v[vgprValuC+16] // min(x, beta)
v_max_f32 v[vgprValuC+16], s[sgpractivationAlpha], v[vgprValuC+16] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+17], s[sgpractivationBeta], v[vgprValuC+17] // min(x, beta)
v_max_f32 v[vgprValuC+17], s[sgpractivationAlpha], v[vgprValuC+17] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+18], s[sgpractivationBeta], v[vgprValuC+18] // min(x, beta)
v_max_f32 v[vgprValuC+18], s[sgpractivationAlpha], v[vgprValuC+18] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+19], s[sgpractivationBeta], v[vgprValuC+19] // min(x, beta)
v_max_f32 v[vgprValuC+19], s[sgpractivationAlpha], v[vgprValuC+19] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_Beta_1:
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

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=1 */
s_cmpk_eq_u32 s[sgprActivationType], 0             // activationType == 0
s_cbranch_scc1 label_Activation_None_3             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_Activation_Gelu_3             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_Activation_Relu_3             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_Activation_Sigmoid_3          // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_Activation_Silu_3             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_Activation_Clamp_3            // Branch if true
label_Activation_None_3:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v1, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_3
label_Activation_Gelu_3:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v1, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+7]           // k1 * x
v_fma_f32 v6, v[vgprValuC+7], v6, 1.0              // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+7], 0.5, v6                  // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+7]           // k1 * x
v_fma_f32 v6, v[vgprValuC+7], v6, 1.0              // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+7], 0.5, v6                  // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+7]           // k1 * x
v_fma_f32 v6, v[vgprValuC+7], v6, 1.0              // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+7], 0.5, v6                  // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+7]           // k1 * x
v_fma_f32 v6, v[vgprValuC+7], v6, 1.0              // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+7], v6                   // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+7], 0.5, v6                  // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_3
label_Activation_Relu_3:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v1, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_3
label_Activation_Sigmoid_3:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v1, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_3
label_Activation_Silu_3:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v1, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_3
label_Activation_Clamp_3:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v1, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,1:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc1            // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]

/* rC *= alpha batchElements=[(0, 0, 0, 2)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (0,0,0,3:vw1)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[20:21], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v22, v6, s20
v_lshlrev_b32 v22, 0x2, v22                        // Bias address scaled by BPE
ds_read_b32 v19, v22 offset:0                      // load Bias
ds_read_b32 v20, v22 offset:256                    // load scaleAlpha
v_add_lshl_u32 v21, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v21, v10, v21, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc3            // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v19, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v21, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_3:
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

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=1 */
s_cmpk_eq_u32 s[sgprActivationType], 0             // activationType == 0
s_cbranch_scc1 label_Activation_None_4             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_Activation_Gelu_4             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_Activation_Relu_4             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_Activation_Sigmoid_4          // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_Activation_Silu_4             // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_Activation_Clamp_4            // Branch if true
label_Activation_None_4:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[24:27], v19 offset:0                // load Bias
ds_read_b128 v[28:31], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(28)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(28)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[24:25], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[26:27], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_4
label_Activation_Gelu_4:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[24:27], v19 offset:0                // load Bias
ds_read_b128 v[28:31], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(28)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(28)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[24:25], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[26:27], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+16]          // k1 * x
v_fma_f32 v6, v[vgprValuC+16], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+16], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+16], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+16], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+17]          // k1 * x
v_fma_f32 v6, v[vgprValuC+17], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+17], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+17], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+17], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+18]          // k1 * x
v_fma_f32 v6, v[vgprValuC+18], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+18], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+18], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+18], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+19]          // k1 * x
v_fma_f32 v6, v[vgprValuC+19], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+19], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+19], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+19], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_4
label_Activation_Relu_4:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[24:27], v19 offset:0                // load Bias
ds_read_b128 v[28:31], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(28)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(28)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[24:25], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[26:27], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_max_f32 v[vgprValuC+16], v[vgprValuC+16], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+17], v[vgprValuC+17], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+18], v[vgprValuC+18], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+19], v[vgprValuC+19], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_4
label_Activation_Sigmoid_4:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[24:27], v19 offset:0                // load Bias
ds_read_b128 v[28:31], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(28)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(28)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[24:25], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[26:27], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_mul_f32 v[vgprValuC+16], 0xbfb8aa3b, v[vgprValuC+16] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+16], v[vgprValuC+16]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+16], 1.0, v[vgprValuC+16]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+16], v[vgprValuC+16]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+17], 0xbfb8aa3b, v[vgprValuC+17] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+17], v[vgprValuC+17]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+17], 1.0, v[vgprValuC+17]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+17], v[vgprValuC+17]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+18], 0xbfb8aa3b, v[vgprValuC+18] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+18], v[vgprValuC+18]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+18], 1.0, v[vgprValuC+18]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+18], v[vgprValuC+18]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+19], 0xbfb8aa3b, v[vgprValuC+19] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+19], v[vgprValuC+19]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+19], 1.0, v[vgprValuC+19]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+19], v[vgprValuC+19]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_4
label_Activation_Silu_4:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[24:27], v19 offset:0                // load Bias
ds_read_b128 v[28:31], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(28)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(28)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[24:25], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[26:27], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+16] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+16], v[vgprValuC+16], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+17] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+17], v[vgprValuC+17], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+18] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+18], v[vgprValuC+18], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+19] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+19], v[vgprValuC+19], v6     // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_4
label_Activation_Clamp_4:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4)                       */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[20:21], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[24:25], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[24:25], s[20:21], s[24:25]             // in0 && in1
s_mul_i32 s20, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s20
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[24:27], v19 offset:0                // load Bias
ds_read_b128 v[28:31], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[24:25]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(28)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(28)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[24:25], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[26:27], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_min_f32 v[vgprValuC+16], s[sgpractivationBeta], v[vgprValuC+16] // min(x, beta)
v_max_f32 v[vgprValuC+16], s[sgpractivationAlpha], v[vgprValuC+16] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+17], s[sgpractivationBeta], v[vgprValuC+17] // min(x, beta)
v_max_f32 v[vgprValuC+17], s[sgpractivationAlpha], v[vgprValuC+17] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+18], s[sgpractivationBeta], v[vgprValuC+18] // min(x, beta)
v_max_f32 v[vgprValuC+18], s[sgpractivationAlpha], v[vgprValuC+18] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+19], s[sgpractivationBeta], v[vgprValuC+19] // min(x, beta)
v_max_f32 v[vgprValuC+19], s[sgpractivationAlpha], v[vgprValuC+19] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_4:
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
