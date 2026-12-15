
/******************************************/
/* Begin Kernel                           */
/******************************************/
.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.protected Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT128x96x256_MI16x16x1_SN_LDSB0_AFC1_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT2_6_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR0_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG64_4_1_WGMXCCn1_WQS0
.globl Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT128x96x256_MI16x16x1_SN_LDSB0_AFC1_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT2_6_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR0_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG64_4_1_WGMXCCn1_WQS0
.p2align 8
.type Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT128x96x256_MI16x16x1_SN_LDSB0_AFC1_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT2_6_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR0_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG64_4_1_WGMXCCn1_WQS0,@function
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT128x96x256_MI16x16x1_SN_LDSB0_AFC1_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT2_6_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR0_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG64_4_1_WGMXCCn1_WQS0
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_accum_offset 256 // accvgpr offset
  .amdhsa_next_free_vgpr 304 // vgprs
  .amdhsa_next_free_sgpr 96 // sgprs
  .amdhsa_group_segment_fixed_size 131072 // lds bytes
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
/* Num AccVGPR=48 */
/* Num SGPR   =96 */

/******************************************/
/* Optimizations and Config:              */
/******************************************/
/* ThreadTile= 8 x 6 */
/* SubGroup= 16 x 16 */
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
  - .name: Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT128x96x256_MI16x16x1_SN_LDSB0_AFC1_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT2_6_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR0_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG64_4_1_WGMXCCn1_WQS0
    .symbol: 'Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT128x96x256_MI16x16x1_SN_LDSB0_AFC1_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT2_6_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR0_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG64_4_1_WGMXCCn1_WQS0.kd'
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
      - .name:            activationAlpha
        .size:            4
        .offset:          216
        .value_kind:      by_value
        .value_type:      f32
      - .name:            activationBeta
        .size:            4
        .offset:          220
        .value_kind:      by_value
        .value_type:      f32
      - .name:            activationType
        .size:            4
        .offset:          224
        .value_kind:      by_value
        .value_type:      u32
      - .name:            batchOffsetD
        .size:            8
        .offset:          228
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetC
        .size:            8
        .offset:          236
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetA
        .size:            8
        .offset:          244
        .value_kind:      by_value
        .value_type:      u64
      - .name:            batchOffsetB
        .size:            8
        .offset:          252
        .value_kind:      by_value
        .value_type:      u64
    .group_segment_fixed_size:   131072
    .kernarg_segment_align:      8
    .kernarg_segment_size:       264
    .max_flat_workgroup_size:    256
    .private_segment_fixed_size: 0
    .sgpr_count:                 96
    .sgpr_spill_count:           0
    .vgpr_count:                 256
    .vgpr_spill_count:           0
    .wavefront_size:             64
...
.end_amdgpu_metadata
Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT128x96x256_MI16x16x1_SN_LDSB0_AFC1_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT2_6_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PLSIN1_PAP0_PGL0_PGR2_PLR0_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG64_4_1_WGMXCCn1_WQS0:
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

.set MT0, 128
.set MT1, 96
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
.set LdsOneBlockSize, 59136
.set LdsBlockEndSize, 118272

/******************************************/
/* Allocate Resources                     */
/******************************************/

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
s_mov_b32 m0, 0x20000                              // LDS clamp at 131072 bytes
v_mov_b32 v[vgprSerial], v0                        // thread serial id

/* remap workgroup to XCCs */
/* Extract WGMXCC [13:10] */
s_lshr_b32 s58, s[sgprWGM], 0xa
s_and_b32 s58, s58, 0xf
s_cmp_gt_u32 s58, 1                                // No mapping if WGMXCC <= 1
s_cbranch_scc0 label_skip_WGMXCC
/* Extract chunk [21:14], K [31:22] */
s_lshr_b32 s72, s[sgprWGM], 0xe
s_and_b32 s72, s72, 0xff
s_lshr_b32 s73, s[sgprWGM], 0x16
s_and_b32 s73, s73, 0x3ff
/* chunk > 1 required for both plain chunked and K-Coherent */
s_cmp_gt_u32 s72, 1                                // chunk > 1?
s_cbranch_scc0 label_skip_chunked
/* chunk > 1: K > 1 -> K-Coherent; else plain chunked */
s_cmp_gt_u32 s73, 1                                // K > 1?
s_cbranch_scc1 label_kcoherent
/* Chiplet Transform Chunked */
s_mul_i32 s75, s58, s72                            // Compute total number of tiles
/* Start of pair-wise integer division. [sWorkGroup0 / s58, s59 / s75] */
v_mov_b32 v8, s58
v_writelane_b32 v8, s75, 1
v_mov_b32 v10, s[sgprWorkGroup0]
v_writelane_b32 v10, s59, 1
v_mov_b32 v12, v8
v_mov_b32 v13, v10
v_cvt_f64_u32 v[8:9], v8
v_rcp_f64 v[8:9], v[8:9]
v_cvt_f64_u32 v[10:11], v10
v_mul_f64 v[8:9], v[8:9], v[10:11]
v_cvt_u32_f64 v8, v[8:9]
v_mul_lo_u32 v9, v8, v12
v_sub_u32 v10, v13, v9
v_cmpx_ge_u32 exec, v10, v12
v_add_u32 v8, v8, 1
s_mov_b64 exec, -1                                 // reset mask
v_mul_lo_u32 v9, v8, v12
v_sub_u32 v10, v13, v9
/* Store quotients to [s76, s74] */
v_readlane_b32 s76, v8, 0
v_readlane_b32 s74, v8, 1
/* Store remainders to [s79, s78] */
v_readlane_b32 s79, v10, 0
v_readlane_b32 s78, v10, 1
/* End of pair-wise integer division. [sWorkGroup0 / s58, s59 / s75] */
s_mul_i32 s74, s74, s75
s_cmp_gt_u32 s[sgprWorkGroup0], s74
s_cbranch_scc1 label_ChipletTransformChunkEnd_0
v_cvt_f64_u32 v[8:9], s72                          // s77 = s76 / s72
v_rcp_f64 v[8:9], v[8:9]                           // s77 = s76 / s72
v_cvt_f64_u32 v[10:11], s76                        // s77 = s76 / s72
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s77 = s76 / s72
v_cvt_u32_f64 v8, v[8:9]                           // s77 = s76 / s72
v_mul_lo_u32 v9, v8, s72                           // s77 = s76 / s72
v_sub_u32 v10, s76, v9                             // s77 = s76 / s72
v_cmpx_ge_u32 exec, v10, s72                       // s77 = s76 / s72
v_add_u32 v8, v8, 1                                // s77 = s76 / s72
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v9, v8, s72                           // s77 = s76 / s72
v_sub_u32 v10, s76, v9                             // s77 = s76 / s72
v_readfirstlane_b32 s77, v8                        // quotient
v_readfirstlane_b32 s78, v10                       // remainder
s_mul_i32 s74, s79, s72
s_mul_i32 s75, s77, s75
s_add_u32 s74, s74, s78
s_add_u32 s[sgprWorkGroup0], s74, s75
label_ChipletTransformChunkEnd_0:
s_branch label_skip_WGMXCC
label_kcoherent:  /// chunked K-Coherent path
/* Pair divmod: [MN, mn] = [numWGs, WG0] / [K, K], remainders [_, k] */
/* Start of pair-wise integer division. [s59 / s73, sWorkGroup0 / s73] */
v_mov_b32 v8, s73
v_writelane_b32 v8, s73, 1
v_mov_b32 v10, s59
v_writelane_b32 v10, s[sgprWorkGroup0], 1
v_mov_b32 v12, v8
v_mov_b32 v13, v10
v_cvt_f64_u32 v[8:9], v8
v_rcp_f64 v[8:9], v[8:9]
v_cvt_f64_u32 v[10:11], v10
v_mul_f64 v[8:9], v[8:9], v[10:11]
v_cvt_u32_f64 v8, v[8:9]
v_mul_lo_u32 v9, v8, v12
v_sub_u32 v10, v13, v9
v_cmpx_ge_u32 exec, v10, v12
v_add_u32 v8, v8, 1
s_mov_b64 exec, -1                                 // reset mask
v_mul_lo_u32 v9, v8, v12
v_sub_u32 v10, v13, v9
/* Store quotients to [s74, s76] */
v_readlane_b32 s74, v8, 0
v_readlane_b32 s76, v8, 1
/* Store remainders to [s77, s75] */
v_readlane_b32 s77, v10, 0
v_readlane_b32 s75, v10, 1
/* End of pair-wise integer division. [s59 / s73, sWorkGroup0 / s73] */
/* K_MN = K * MN; skip conversion for tail WGs */
s_mul_i32 s77, s73, s74
s_cmp_ge_u32 s[sgprWorkGroup0], s77                // WorkGroup0 >= K*MN?
s_cbranch_scc1 label_skip_kconvert
/* WorkGroup0 = mn + MN * k  (K-last position) */
s_mul_i32 s75, s74, s75
s_add_u32 s[sgprWorkGroup0], s76, s75
label_skip_kconvert:  /// tail WG: skip K-first to K-last conversion
/* chiplet_transform_chunked in K-last space */
/* Chiplet Transform Chunked */
s_mul_i32 s75, s58, s72                            // Compute total number of tiles
/* Start of pair-wise integer division. [sWorkGroup0 / s58, s59 / s75] */
v_mov_b32 v8, s58
v_writelane_b32 v8, s75, 1
v_mov_b32 v10, s[sgprWorkGroup0]
v_writelane_b32 v10, s59, 1
v_mov_b32 v12, v8
v_mov_b32 v13, v10
v_cvt_f64_u32 v[8:9], v8
v_rcp_f64 v[8:9], v[8:9]
v_cvt_f64_u32 v[10:11], v10
v_mul_f64 v[8:9], v[8:9], v[10:11]
v_cvt_u32_f64 v8, v[8:9]
v_mul_lo_u32 v9, v8, v12
v_sub_u32 v10, v13, v9
v_cmpx_ge_u32 exec, v10, v12
v_add_u32 v8, v8, 1
s_mov_b64 exec, -1                                 // reset mask
v_mul_lo_u32 v9, v8, v12
v_sub_u32 v10, v13, v9
/* Store quotients to [s76, s74] */
v_readlane_b32 s76, v8, 0
v_readlane_b32 s74, v8, 1
/* Store remainders to [s79, s78] */
v_readlane_b32 s79, v10, 0
v_readlane_b32 s78, v10, 1
/* End of pair-wise integer division. [sWorkGroup0 / s58, s59 / s75] */
s_mul_i32 s74, s74, s75
s_cmp_gt_u32 s[sgprWorkGroup0], s74
s_cbranch_scc1 label_ChipletTransformChunkEnd_1
v_cvt_f64_u32 v[8:9], s72                          // s77 = s76 / s72
v_rcp_f64 v[8:9], v[8:9]                           // s77 = s76 / s72
v_cvt_f64_u32 v[10:11], s76                        // s77 = s76 / s72
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s77 = s76 / s72
v_cvt_u32_f64 v8, v[8:9]                           // s77 = s76 / s72
v_mul_lo_u32 v9, v8, s72                           // s77 = s76 / s72
v_sub_u32 v10, s76, v9                             // s77 = s76 / s72
v_cmpx_ge_u32 exec, v10, s72                       // s77 = s76 / s72
v_add_u32 v8, v8, 1                                // s77 = s76 / s72
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v9, v8, s72                           // s77 = s76 / s72
v_sub_u32 v10, s76, v9                             // s77 = s76 / s72
v_readfirstlane_b32 s77, v8                        // quotient
v_readfirstlane_b32 s78, v10                       // remainder
s_mul_i32 s74, s79, s72
s_mul_i32 s75, s77, s75
s_add_u32 s74, s74, s78
s_add_u32 s[sgprWorkGroup0], s74, s75
label_ChipletTransformChunkEnd_1:
s_branch label_skip_WGMXCC
label_skip_chunked:  /// skip chunked remap; fall to contiguous group
/* divmod(old_wg, WGMXCC) */
v_cvt_f64_u32 v[8:9], s58                          // s75 = s[sgprWorkGroup0] / s58
v_rcp_f64 v[8:9], v[8:9]                           // s75 = s[sgprWorkGroup0] / s58
v_cvt_f64_u32 v[10:11], s[sgprWorkGroup0]          // s75 = s[sgprWorkGroup0] / s58
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s75 = s[sgprWorkGroup0] / s58
v_cvt_u32_f64 v8, v[8:9]                           // s75 = s[sgprWorkGroup0] / s58
v_mul_lo_u32 v9, v8, s58                           // s75 = s[sgprWorkGroup0] / s58
v_sub_u32 v10, s[sgprWorkGroup0], v9               // s75 = s[sgprWorkGroup0] / s58
v_cmpx_ge_u32 exec, v10, s58                       // s75 = s[sgprWorkGroup0] / s58
v_add_u32 v8, v8, 1                                // s75 = s[sgprWorkGroup0] / s58
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v9, v8, s58                           // s75 = s[sgprWorkGroup0] / s58
v_sub_u32 v10, s[sgprWorkGroup0], v9               // s75 = s[sgprWorkGroup0] / s58
v_readfirstlane_b32 s75, v8                        // quotient
v_readfirstlane_b32 s76, v10                       // remainder
/* divmod(numWGs, WGMXCC) -- preloaded tmpSgprNumWorkGroups (== skGrid) */
v_cvt_f64_u32 v[8:9], s58                          // s77 = s59 / s58
v_rcp_f64 v[8:9], v[8:9]                           // s77 = s59 / s58
v_cvt_f64_u32 v[10:11], s59                        // s77 = s59 / s58
v_mul_f64 v[8:9], v[8:9], v[10:11]                 // s77 = s59 / s58
v_cvt_u32_f64 v8, v[8:9]                           // s77 = s59 / s58
v_mul_lo_u32 v9, v8, s58                           // s77 = s59 / s58
v_sub_u32 v10, s59, v9                             // s77 = s59 / s58
v_cmpx_ge_u32 exec, v10, s58                       // s77 = s59 / s58
v_add_u32 v8, v8, 1                                // s77 = s59 / s58
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v9, v8, s58                           // s77 = s59 / s58
v_sub_u32 v10, s59, v9                             // s77 = s59 / s58
v_readfirstlane_b32 s77, v8                        // quotient
v_readfirstlane_b32 s78, v10                       // remainder
s_cmp_lt_u32 s76, s78
s_cselect_b32 s58, 0x1, 0x0                        // Select multiplier
s_cselect_b32 s79, 0x0, s78                        // Select remainder
s_add_u32 s77, s77, s58                            // Adjust multiplier
s_add_u32 s[sgprWorkGroup0], s75, s79
s_mul_i32 s58, s76, s77
s_add_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s58
label_skip_WGMXCC:  /// skip WGMXCC if no enough WGs to remap
s_cmp_eq_u32 s57, 3
s_cbranch_scc1 label_ArgType3_Routed_To_ArgType0
s_cmp_eq_u32 s57, 0
s_cbranch_scc0 label_MultiGemm
label_ArgType3_Routed_To_ArgType0:
s_lshr_b32 s[sgprNumWorkGroups0], s[sgprSizesFree+0], 7 // s[sgprNumWorkGroups0] = s[sgprSizesFree+0] / 128
s_and_b32 s58, 127, s[sgprSizesFree+0]             // s58 = s[sgprSizesFree+0] % 128
s_cmp_gt_u32 s58, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups0], s[sgprNumWorkGroups0], 0 // Increment if remainder > 0
s_mul_hi_u32 s73, s[sgprSizesFree+1], 89478486     // STATIC_DIV: divisor=96
s_mul_i32 s72, s[sgprSizesFree+1], 89478486        // tmp = dividend * magic
s_lshr_b64 s[72:73], s[72:73], 33                  // tmp = (dividend * magic) >> shift
s_mov_b32 s[sgprNumWorkGroups1], s72               // quotient
s_mul_i32 s72, s[sgprNumWorkGroups1], 96           // quotient*divisor
s_sub_u32 s58, s[sgprSizesFree+1], s72             // rReg = dividend - quotient*divisor
s_cmp_gt_u32 s58, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups1], s[sgprNumWorkGroups1], 0 // Increment if remainder > 0
s_waitcnt lgkmcnt(0)                               // wait for 132/0 bytes of kern args over preload
s_branch label_MultiGemmEnd
label_MultiGemm:

/* Check if custom structure pointer is null */
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_IsExternalValid               // branch if ArgType == 2
s_mov_b32 s12, 212                                 // KernArgAddressOffset
s_mul_i32 s78, s56, 4
s_mov_b64 s[72:73], s[sgprKernArgAddress:sgprKernArgAddress+1]
s_branch label_IsExternalValidEnd
label_IsExternalValid:
s_mov_b32 s12, 284
s_mov_b32 s78, 0
s_mov_b64 s[72:73], s[sgprKernArgAddress:sgprKernArgAddress+1]
label_IsExternalValidEnd:

/* Grouped Gemm:: prefetch 1 arg load */
s_mov_b32 s11, 1
s_mov_b32 s79, 0
s_load_dwordx4 s[16:19], s[72:73], s78
s_cmpk_eq_u32 s56, 1                               // if gemm_count is 1?
s_cbranch_scc1 label_wgTable_noLoadLoop

/* Grouped Gemm:: accumulate numTiles for each gemm */
/* Grouped Gemm:: loop start */
label_Loop_GemmCount:
s_waitcnt lgkmcnt(0)
s_lshr_b32 s76, s16, 7                             // s76 = s16 / 128
s_and_b32 s74, 127, s16                            // s74 = s16 % 128
s_addc_u32 s76, s76, 0
s_mul_hi_u32 s75, s17, 89478486                    // STATIC_DIV: divisor=96
s_mul_i32 s74, s17, 89478486                       // tmp = dividend * magic
s_lshr_b64 s[74:75], s[74:75], 33                  // tmp0 = quotient
s_mul_i32 s75, s74, 96                             // tmp1 = quotient * divisor
s_cmp_lg_u32 s75, s17                              // if (quotient * divisor != dividend), result+=1
s_addc_u32 s77, s74, 0                             // if (quotient * divisor != dividend), result+=1
s_mul_i32 s76, s76, s77
s_mul_i32 s76, s76, s18
s_add_u32 s79, s79, s76
s_cmp_lt_u32 s[sgprWorkGroup0], s79
s_cbranch_scc1 label_FOUND
s_add_u32 s78, s78, s12
s_load_dwordx4 s[16:19], s[72:73], s78
s_add_u32 s11, s11, 1
s_cmp_lt_u32 s11, s56
s_cbranch_scc1 label_Loop_GemmCount

/* Grouped Gemm:: noLoadLoop */
label_wgTable_noLoadLoop:
s_waitcnt lgkmcnt(0)
s_lshr_b32 s76, s16, 7                             // s76 = s16 / 128
s_and_b32 s74, 127, s16                            // s74 = s16 % 128
s_addc_u32 s76, s76, 0
s_mul_hi_u32 s75, s17, 89478486                    // STATIC_DIV: divisor=96
s_mul_i32 s74, s17, 89478486                       // tmp = dividend * magic
s_lshr_b64 s[74:75], s[74:75], 33                  // tmp0 = quotient
s_mul_i32 s75, s74, 96                             // tmp1 = quotient * divisor
s_cmp_lg_u32 s75, s17                              // if (quotient * divisor != dividend), result+=1
s_addc_u32 s77, s74, 0                             // if (quotient * divisor != dividend), result+=1
s_mul_i32 s76, s76, s77
s_mul_i32 s76, s76, s18
s_add_u32 s79, s79, s76

/* Grouped Gemm:: gemmIndex found */
label_FOUND:
s_sub_u32 s73, s11, 1
s_sub_u32 s72, s79, s76
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s72
/* Check if custom structure pointer is null */
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalStruct            // branch if ArgType == 2

/* Grouped Gemm: offset argument address to gemm */
/* Grouped Gemm: offset address from wg_table_start to args_start */
s_lshl2_add_u32 s[sgprKernArgAddress], s56, s[sgprKernArgAddress]
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0
/* Grouped Gemm: offset address from args_start to gemm_start */
s_mul_i32 s73, s73, 212                            // KernArgAddressOffset
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], s73
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0

/* Load Kernel Args */
s_load_dwordx16 s[20:35], s[sgprKernArgAddress:sgprKernArgAddress+1], 16 // 16
s_load_dwordx16 s[36:51], s[sgprKernArgAddress:sgprKernArgAddress+1], 80 // 80
s_load_dwordx4 s[52:55], s[sgprKernArgAddress:sgprKernArgAddress+1], 144 // 144
s_branch label_LoadExternalStructEnd
label_LoadExternalStruct:
/* Grouped Gemm: offset address from args_start to gemm_start */
s_mul_i32 s73, s73, 284
s_add_u32 s[sgprKernArgAddress], s[sgprKernArgAddress], s73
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
s_lshr_b32 s[sgprNumWorkGroups0], s[sgprSizesFree+0], 7 // s[sgprNumWorkGroups0] = s[sgprSizesFree+0] / 128
s_and_b32 s58, 127, s[sgprSizesFree+0]             // s58 = s[sgprSizesFree+0] % 128
s_cmp_gt_u32 s58, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups0], s[sgprNumWorkGroups0], 0 // Increment if remainder > 0
s_mul_hi_u32 s73, s[sgprSizesFree+1], 89478486     // STATIC_DIV: divisor=96
s_mul_i32 s72, s[sgprSizesFree+1], 89478486        // tmp = dividend * magic
s_lshr_b64 s[72:73], s[72:73], 33                  // tmp = (dividend * magic) >> shift
s_mov_b32 s[sgprNumWorkGroups1], s72               // quotient
s_mul_i32 s72, s[sgprNumWorkGroups1], 96           // quotient*divisor
s_sub_u32 s58, s[sgprSizesFree+1], s72             // rReg = dividend - quotient*divisor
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
.set sgprSrdB, 72
.set sgprSrdMXSA, 76
.set sgprSrdMXSB, 80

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
s_nop 0 // hazscan: valu-sgpr-valu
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
s_nop 0 // hazscan: valu-exec-rwlane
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
s_nop 0 // hazscan: valu-exec-rwlane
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
s_nop 0 // hazscan: valu-exec-rwlane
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
s_cbranch_scc1 label_NoBranch_2                    // Only branch on scc0
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s40, label_KernelEnd, 4                  // target branch offset
s_add_u32 s38, s38, s40                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_setpc_b64 s[38:39]                               // branch to label_KernelEnd
label_NoBranch_2:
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
s_nop 0 // hazscan: valu-exec-rwlane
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
s_nop 0 // hazscan: valu-exec-rwlane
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
s_cbranch_scc1 label_NoBranch_4                    // Only branch on scc0
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_KernelEnd, 4                  // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_KernelEnd
label_NoBranch_4:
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
s_nop 0 // hazscan: valu-exec-rwlane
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
s_nop 0 // hazscan: valu-exec-rwlane
v_readfirstlane_b32 s[sgprWorkGroup1], v8          // quotient
v_readfirstlane_b32 s[sgprWorkGroup0], v9          // remainder

v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0                // s[Alpha] == 0.0f ?
s_cbranch_vccz label_SKAlphaCheck                  // branch if s[Alpha] != 0
s_cmp_eq_u32 s[sgprStreamKLocalStart], 0           // does wg start tile?
s_cbranch_scc1 label_NoBranch_6                    // Only branch on scc0
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_PersistentLoopClose, 4        // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_PersistentLoopClose
label_NoBranch_6:
v_readfirstlane_b32 s13, v1
s_mov_b32 s[sgprStreamKLocalEnd], s13              // Skip iterations
label_SKAlphaCheck:
/* WGM Calculation */
s_mov_b32 s13, s[sgprWGM]                          // Restore WGM
s_and_b32 s13, s13, 0x3ff                          // extract bits [9:0]
s_xor_b32 s13, s13, 0x200                          // flip sign bit
s_sub_u32 s13, s13, 0x200                          // sign-extend 10-bit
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
s_nop 1 // hazscan: valu-exec-rwlane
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
s_nop 1 // hazscan: valu-exec-rwlane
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
s_nop 1 // hazscan: valu-exec-rwlane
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
s_nop 1 // hazscan: valu-exec-rwlane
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
s_mov_b32 s13, 32                                  // A: row offset
v_mov_b32 v11, 0                                   // A: one wave per partition
v_mov_b32 v12, v8                                  // A: partition = waveId
v_lshlrev_b32 v11, 0x3, v11                        // A: local row offset
v_mul_lo_u32 v12, s13, v12                         // A: wave row offset
v_add_u32 v9, v11, v12                             // A: row offset
s_mov_b32 s13, 96                                  // B: row offset
v_and_b32 v11, 0x3, v8                             // B: waveId % 4
v_lshrrev_b32 v12, 0x2, v8                         // B: waveId / 4
v_lshlrev_b32 v11, 0x3, v11                        // B: local row offset
v_mul_lo_u32 v12, s13, v12                         // B: wave row offset
v_add_u32 v10, v11, v12                            // B: row offset
v_lshlrev_b32 v9, 0x7, v9                          // Apply wave-specific offset for A
v_lshlrev_b32 v10, 0x7, v10                        // Apply wave-specific offset for B
s_nop 0                                            // Wait for VGPR to be ready
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrA], v9 // Store base LDS offset, will be modified
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrB], v10 // Store base LDS offset, will be modified
s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 0x8000
s_add_u32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], 65536
s_xor_b32 s[sgprSwapA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSwapB], s[sgprLocalWriteBaseAddrB], 65536
s_xor_b32 s[sgprSwapB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Compute shared offsets used by m0 in DTL loads */
v_lshrrev_b32 v8, 0x6, v[vgprSerial]               // Wave Id
v_lshlrev_b32 v8, 0xa, v8                          // Apply wave-specific common offset (1024) for A/B
s_nop 0                                            // Wait for VGPR to be ready
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrMXSA], v8 // Store base LDS offset, will be modified
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrMXSB], v8 // Store base LDS offset, will be modified
s_add_u32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], 0xe000
s_add_u32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], 0xf000
s_add_u32 s[sgprSwapMXSA], s[sgprLocalWriteBaseAddrMXSA], 65536
s_xor_b32 s[sgprSwapMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
s_add_u32 s[sgprSwapMXSB], s[sgprLocalWriteBaseAddrMXSB], 65536
s_xor_b32 s[sgprSwapMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]

/* global read addresses: addresses a */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s87, s[sgprWorkGroup0], 128           // WorkGroup[01] * roundup(MT/1)
s_mul_i32 s86, s[sgprWorkGroup0], 128              // WorkGroup[01] * roundup(MT/1)
s_sub_u32 s84, s[sgprSizeI], s86                   // numToEnd = size - WG*MT
s_min_u32 s84, s84, 128                            // min (numBlkToEnd, roundup(MT/1))
s_sub_u32 s84, s84, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s85, s84, s[sgprStrideA0I]            // numLine * stride
s_mul_i32 s84, s84, s[sgprStrideA0I]               // numLine * stride
s_add_u32 s84, s84, 256                            // + DepthU (one K step)
s_lshl_b32 s[sgprSrdA+2], s84, 0                   // buffer_load limit for A (tile-boundary, avoids 32-bit overflow) (multiple bpe)
s_mul_hi_u32 s87, s86, s[sgprStrideA0I]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s86, s86, s[sgprStrideA0I]               // tlu=0, scaled tile-offset by stride
s_mul_i32 s84, s[sgprStreamKLocalStart], 256       // StreamK tile start offset
s_mul_hi_u32 s85, s84, constStrideAL               // StreamK tile start offset
s_mul_i32 s84, s84, constStrideAL                  // StreamK tile start offset
s_add_u32 s86, s86, s84                            // accum GsuOffset term to tilestart
s_addc_u32 s87, s87, s85                           // accum GsuOffset term to tilestart
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadA
s_mul_i32 s84, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadA_End
s_add_u32 s84, s84, s[sgprAddressA+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s85, s[sgprAddressA+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdA:sgprSrdA+1], s[84:85], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[84:85], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xe4 // Load batchOffsetA from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdA+0], s[sgprSrdA+0], s84        // Add batch offset to A address (low)
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], s85       // Add batch offset to A address (high)
s_sub_u32 s[sgprSrdA+0], s[sgprSrdA+0], 0          // pre-pad to make room for possible pointer shift
s_subb_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // pre-pad to make room for possible pointer shift
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdA+0], s86, s[sgprSrdA+0]        // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdA+1], s87, s[sgprSrdA+1]       // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadA_End
label_StridedBatchedGemmLoadA:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s85, s[sgprStrideAK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s84, s[sgprStrideAK], s[sgprWorkGroup2]  // Stride*WG
s_add_u32 s86, s86, s84                            // accum wg term to tilestart
s_addc_u32 s87, s87, s85                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdA+0], s[sgprAddressA+0], s86    // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdA+1], s[sgprAddressA+1], s87   // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadA_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdA+3], Srd127_96                 // Set bits 127_96 in SRD

/* global read addresses: addresses mxsa */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s87, s[sgprWorkGroup0], 4             // WorkGroup[01] * roundup(MT/32)
s_mul_i32 s86, s[sgprWorkGroup0], 4                // WorkGroup[01] * roundup(MT/32)
s_add_u32 s84, s[sgprSizeI], 31                    // size + 32 - 1
s_lshr_b32 s84, s84, 5                             // roundup(size/32)
s_sub_u32 s84, s84, s86                            // numBlkToEnd = roundUp(size/32) - tileStart_blk
s_min_u32 s84, s84, 4                              // min (numBlkToEnd, roundup(MT/32))
s_sub_u32 s84, s84, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s85, s84, s[sgprStrideMXSA0I]         // numLine * stride
s_mul_i32 s84, s84, s[sgprStrideMXSA0I]            // numLine * stride
s_add_u32 s[sgprSrdMXSA+2], s84, 256               // buffer_load limit for MXSA
s_mul_hi_u32 s87, s86, s[sgprStrideMXSA0I]         // tlu=0, scaled tile-offset by stride
s_mul_i32 s86, s86, s[sgprStrideMXSA0I]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s84, s[sgprStreamKLocalStart], 256       // StreamK tile start offset
s_mul_hi_u32 s85, s84, 1                           // StreamK tile start offset
s_mul_i32 s84, s84, 1                              // StreamK tile start offset
s_add_u32 s86, s86, s84                            // accum GsuOffset term to tilestart
s_addc_u32 s87, s87, s85                           // accum GsuOffset term to tilestart
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadMXSA
s_mul_i32 s84, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadMXSA_End
s_add_u32 s84, s84, s[sgprAddressMXSA+0]           // Offsetting to the location [Lower half of address]
s_addc_u32 s85, s[sgprAddressMXSA+1], 0            // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdMXSA:sgprSrdMXSA+1], s[84:85], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[84:85], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xec // Load batchOffsetMXSA from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdMXSA+0], s[sgprSrdMXSA+0], s84  // Add batch offset to MXSA address (low)
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], s85 // Add batch offset to MXSA address (high)
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSA+0], s86, s[sgprSrdMXSA+0]  // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSA+1], s87, s[sgprSrdMXSA+1] // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadMXSA_End
label_StridedBatchedGemmLoadMXSA:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s85, s[sgprStrideMXSAK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s84, s[sgprStrideMXSAK], s[sgprWorkGroup2] // Stride*WG
s_add_u32 s86, s86, s84                            // accum wg term to tilestart
s_addc_u32 s87, s87, s85                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSA+0], s[sgprAddressMXSA+0], s86 // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSA+1], s[sgprAddressMXSA+1], s87 // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadMXSA_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdMXSA+3], Srd127_96              // Set bits 127_96 in SRD

/* global read addresses: addresses b */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s87, s[sgprWorkGroup1], 96            // WorkGroup[01] * roundup(MT/1)
s_mul_i32 s86, s[sgprWorkGroup1], 96               // WorkGroup[01] * roundup(MT/1)
s_sub_u32 s84, s[sgprSizeJ], s86                   // numToEnd = size - WG*MT
s_min_u32 s84, s84, 96                             // min (numBlkToEnd, roundup(MT/1))
s_sub_u32 s84, s84, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s85, s84, s[sgprStrideB1J]            // numLine * stride
s_mul_i32 s84, s84, s[sgprStrideB1J]               // numLine * stride
s_add_u32 s84, s84, 256                            // + DepthU (one K step)
s_lshl_b32 s[sgprSrdB+2], s84, 0                   // buffer_load limit for B (tile-boundary, avoids 32-bit overflow) (multiple bpe)
s_mul_hi_u32 s87, s86, s[sgprStrideB1J]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s86, s86, s[sgprStrideB1J]               // tlu=0, scaled tile-offset by stride
s_mul_i32 s84, s[sgprStreamKLocalStart], 256       // StreamK tile start offset
s_mul_hi_u32 s85, s84, constStrideBL               // StreamK tile start offset
s_mul_i32 s84, s84, constStrideBL                  // StreamK tile start offset
s_add_u32 s86, s86, s84                            // accum GsuOffset term to tilestart
s_addc_u32 s87, s87, s85                           // accum GsuOffset term to tilestart
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadB
s_mul_i32 s84, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadB_End
s_add_u32 s84, s84, s[sgprAddressB+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s85, s[sgprAddressB+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdB:sgprSrdB+1], s[84:85], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[84:85], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xec // Load batchOffsetB from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdB+0], s[sgprSrdB+0], s84        // Add batch offset to B address (low)
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], s85       // Add batch offset to B address (high)
s_sub_u32 s[sgprSrdB+0], s[sgprSrdB+0], 0          // pre-pad to make room for possible pointer shift
s_subb_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // pre-pad to make room for possible pointer shift
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdB+0], s86, s[sgprSrdB+0]        // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdB+1], s87, s[sgprSrdB+1]       // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadB_End
label_StridedBatchedGemmLoadB:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s85, s[sgprStrideBK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s84, s[sgprStrideBK], s[sgprWorkGroup2]  // Stride*WG
s_add_u32 s86, s86, s84                            // accum wg term to tilestart
s_addc_u32 s87, s87, s85                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdB+0], s[sgprAddressB+0], s86    // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdB+1], s[sgprAddressB+1], s87   // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadB_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdB+3], Srd127_96                 // Set bits 127_96 in SRD

/* global read addresses: addresses mxsb */
/* max read offset = size[n] * stride[n-1] */
s_mul_hi_u32 s87, s[sgprWorkGroup1], 3             // WorkGroup[01] * roundup(MT/32)
s_mul_i32 s86, s[sgprWorkGroup1], 3                // WorkGroup[01] * roundup(MT/32)
s_add_u32 s84, s[sgprSizeJ], 31                    // size + 32 - 1
s_lshr_b32 s84, s84, 5                             // roundup(size/32)
s_sub_u32 s84, s84, s86                            // numBlkToEnd = roundUp(size/32) - tileStart_blk
s_min_u32 s84, s84, 3                              // min (numBlkToEnd, roundup(MT/32))
s_sub_u32 s84, s84, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s85, s84, s[sgprStrideMXSB1J]         // numLine * stride
s_mul_i32 s84, s84, s[sgprStrideMXSB1J]            // numLine * stride
s_add_u32 s[sgprSrdMXSB+2], s84, 256               // buffer_load limit for MXSB
s_mul_hi_u32 s87, s86, s[sgprStrideMXSB1J]         // tlu=0, scaled tile-offset by stride
s_mul_i32 s86, s86, s[sgprStrideMXSB1J]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s84, s[sgprStreamKLocalStart], 256       // StreamK tile start offset
s_mul_hi_u32 s85, s84, 1                           // StreamK tile start offset
s_mul_i32 s84, s84, 1                              // StreamK tile start offset
s_add_u32 s86, s86, s84                            // accum GsuOffset term to tilestart
s_addc_u32 s87, s87, s85                           // accum GsuOffset term to tilestart
s_and_b32 s13, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s13, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadMXSB
s_mul_i32 s84, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadMXSB_End
s_add_u32 s84, s84, s[sgprAddressMXSB+0]           // Offsetting to the location [Lower half of address]
s_addc_u32 s85, s[sgprAddressMXSB+1], 0            // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdMXSB:sgprSrdMXSB+1], s[84:85], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[84:85], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xec // Load batchOffsetMXSB from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdMXSB+0], s[sgprSrdMXSB+0], s84  // Add batch offset to MXSB address (low)
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], s85 // Add batch offset to MXSB address (high)
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSB+0], s86, s[sgprSrdMXSB+0]  // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSB+1], s87, s[sgprSrdMXSB+1] // SRD base = Address+ tileStart1
s_branch label_StridedBatchedGemmLoadMXSB_End
label_StridedBatchedGemmLoadMXSB:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s85, s[sgprStrideMXSBK], s[sgprWorkGroup2] // Stride*WG
s_mul_i32 s84, s[sgprStrideMXSBK], s[sgprWorkGroup2] // Stride*WG
s_add_u32 s86, s86, s84                            // accum wg term to tilestart
s_addc_u32 s87, s87, s85                           // accum wg term to tilestart
                                                   // tileStart (bpe is 1, do nothing)
s_add_u32 s[sgprSrdMXSB+0], s[sgprAddressMXSB+0], s86 // SRD base = Address+ tileStart0
s_addc_u32 s[sgprSrdMXSB+1], s[sgprAddressMXSB+1], s87 // SRD base = Address+ tileStart1
label_StridedBatchedGemmLoadMXSB_End:  /// End Computing the Batch Matrix's base address for Strided Batched
s_mov_b32 s[sgprSrdMXSB+3], Srd127_96              // Set bits 127_96 in SRD
/* TileInfo(tc=A, geometry=ABTilePair, mmaTileShape=[16, 128], localMMATileGrid=[2, 2], localSubtileGrid=[2, 2]) */
/* TileInfo(tc=B, geometry=ABTilePair, mmaTileShape=[16, 128], localMMATileGrid=[6, 2], localSubtileGrid=[6, 2]) */
/* TileInfo(tc=MXSA, geometry=MXScaleTilePair, mmaTileShape=[16, 4], localMMATileGrid=[2, 2], localSubtileGrid=[1, 1]) */
/* TileInfo(tc=MXSB, geometry=MXScaleTilePair, mmaTileShape=[16, 4], localMMATileGrid=[6, 2], localSubtileGrid=[1, 1]) */
/* TileInfo(tc=D, geometry=CDTile_1x1, mmaTileShape=[16, 16], localMMATileGrid=[2, 6], localSubtileGrid=[2.0, 6.0]) */
// Allocating v[8, 9] for A GR
// Allocating v[10, 12] for A LR
// Allocating v[11, 13] for A LR Swap
// Allocating v[14] for B GR
// Allocating v[15, 17] for B LR
// Allocating v[16, 18] for B LR Swap
// Allocating v[19] for MXSA GR
// Allocating v[20] for MXSA LR
// Allocating v[21] for MXSA LR Swap
// Allocating v[22] for MXSB GR
// Allocating v[23] for MXSB LR
// Allocating v[24] for MXSB LR Swap
/* GR Offset Calculation for Subtile Based Tiling */
v_lshrrev_b32 v30, 0x6, v[vgprSerial]              // Wave Id
v_and_b32 v31, v[vgprSerial], 63
v_and_b32 v25, v[vgprSerial], 7                    // get col_id in wave for 16B load
v_lshrrev_b32 v27, 0x3, v31                        // row id within wave
/* Swizzling */
v_lshrrev_b32 v32, 0x3, v31                        // row id within wave
v_lshrrev_b32 v32, 0x1, v32                        // lds row id
v_and_b32 v33, v32, 0x1                            // swap_bit = ldsRowId & 1
v_lshlrev_b32 v33, 0x2, v33                        // swap_bit * 4
v_xor_b32 v25, v25, v33                            // FP8 step1: block-swap colIdA
v_mov_b32 v26, v25                                 // colIdB = colIdA
v_and_b32 v33, v30, 0x1                            // wave_half = waveId & 1
v_lshlrev_b32 v33, 0x1, v33                        // rotation = wave_half * 2
v_and_b32 v34, v26, 0x4                            // FP8 step2: block_bit = colId & 4
v_and_b32 v26, v26, 0x3                            // K_group = colId & 3
v_add_u32 v26, v26, v33                            // K_group + rotation
v_and_b32 v26, v26, 0x3                            // (K_group+rotation) % 4
v_add_u32 v26, v26, v34                            // K_group_rot + block_bit
s_mov_b32 s38, 32                                  // A: row offset
v_mov_b32 v32, 0                                   // A: one wave per partition
v_mov_b32 v33, v30                                 // A: partition = waveId
v_lshlrev_b32 v32, 0x3, v32                        // A: local row offset
v_mul_lo_u32 v33, s38, v33                         // A: wave row offset
v_add_u32 v28, v32, v33                            // A: row offset
s_mov_b32 s38, 96                                  // B: row offset
v_and_b32 v32, 0x3, v30                            // B: waveId % 4
v_lshrrev_b32 v33, 0x2, v30                        // B: waveId / 4
v_lshlrev_b32 v32, 0x3, v32                        // B: local row offset
v_mul_lo_u32 v33, s38, v33                         // B: wave row offset
v_add_u32 v29, v32, v33                            // B: row offset
v_add_u32 v28, v27, v28                            // A: row offset
v_lshlrev_b32 v33, 0x4, v25                        // scale col_id by load_width
v_mul_lo_u32 v32, s[sgprStrideA0I], v28            // A: rowId * stride
v_lshlrev_b32 v32, 0x3, v32                        // A: rowId*stride*bpe
v_lshrrev_b32 v32, 0x3, v32                        // to bytes
v_add_u32 v8, v33, v32                             // A: GR row_offset
v_add_u32 v28, 8, v28                              // A: advance row for GR offset 1
v_and_b32 v33, v25, 0x4                            // A: block_bit = colId & 4
v_and_b32 v32, v25, 0x3                            // A: K_group = colId & 3
v_add_u32 v32, v32, 0x2                            // A: K_group + 2
v_and_b32 v32, v32, 0x3                            // A: (K_group+2) % 4
v_add_u32 v32, v32, v33                            // A: K_group_rot + block_bit
v_lshlrev_b32 v34, 0x4, v32                        // scale col_id by load_width
v_mul_lo_u32 v33, s[sgprStrideA0I], v28            // A: rowId * stride
v_lshlrev_b32 v33, 0x3, v33                        // A: rowId*stride*bpe
v_lshrrev_b32 v33, 0x3, v33                        // to bytes
v_add_u32 v9, v34, v33                             // A: GR row_offset
v_add_u32 v29, v27, v29                            // B: row offset
v_lshlrev_b32 v33, 0x4, v26                        // scale col_id by load_width
v_mul_lo_u32 v32, s[sgprStrideB1J], v29            // B: rowId * stride
v_lshlrev_b32 v32, 0x3, v32                        // B: rowId*stride*bpe
v_lshrrev_b32 v32, 0x3, v32                        // to bytes
v_add_u32 v14, v33, v32                            // B: GR row_offset
s_mul_i32 s13, 0x10, s[sgprStrideA0I]              // A: 16 rows offset, stride 16, 1
s_mul_i32 s14, 0x20, s[sgprStrideB1J]              // B: 32 rows offset, stride 32, 1
s_mul_i32 s15, 0x40, s[sgprStrideB1J]              // B: 32 rows offset, stride 32, 2
/* LR Offset Calculation for Subtile Based Tiling */
v_and_b32 v25, v[vgprSerial], 15                   // lane16 = laneId % 16
v_and_b32 v26, v[vgprSerial], 63                   // laneId
v_lshrrev_b32 v26, 0x4, v26                        // lane16Group = laneId // 16
v_lshrrev_b32 v27, 0x3, v25                        // lane16 >> 3 (1 if M-row >= 8)
v_lshlrev_b32 v27, 0x1, v27                        // rotation = 2 * (lane16 >> 3)
v_add_u32 v29, v26, v27                            // lane16Group + rotation
v_and_b32 v29, v29, 0x3                            // finalColId = (lane16Group + rotation) % 4
v_lshrrev_b32 v27, 0x1, v25                        // lane16 >> 1
v_and_b32 v27, v27, 0x1                            // swap_bit
v_lshlrev_b32 v27, 0x2, v27                        // swap_val = swap_bit * 4
v_add_u32 v29, v29, v27                            // colOffset_0 = finalColId + swap_val
v_xor_b32 v30, v29, 0x4                            // colOffset_1 = colOffset_0 ^ 4
v_lshlrev_b32 v28, 0x7, v25                        // rowOffset = lane16 * 128
v_lshlrev_b32 v10, 0x4, v29                        // A: col0 * 16
v_add_u32 v10, v10, v28                            // A: offset[0]
v_lshlrev_b32 v12, 0x4, v30                        // A: col1 * 16
v_add_u32 v12, v12, v28                            // A: offset[1]
v_lshlrev_b32 v15, 0x4, v29                        // B: col0 * 16
v_add_u32 v15, v15, v28                            // B: offset[0]
v_lshlrev_b32 v17, 0x4, v30                        // B: col1 * 16
v_add_u32 v17, v17, v28                            // B: offset[1]
v_lshrrev_b32 v25, 0x6, v[vgprSerial]              // waveId
s_mov_b32 s38, 0x1000                              // A: interleave stride
v_mul_lo_u32 v25, s38, v25
v_add_u32 v10, v10, v25                            // A: wave partition LR offset
v_add_u32 v12, v12, v25                            // A: wave partition LR offset
s_mov_b32 s38, 32768                               // ldsStartOffsetB
v_add_u32 v15, s38, v15                            // B matrix offset in LDS
v_add_u32 v17, s38, v17                            // B matrix offset in LDS
s_mov_b32 s38, 65536                               // Store Total Lds Size for one buffer
v_add_u32 v11, v10, s38
v_xor_b32 v11, v10, v11
v_add_u32 v13, v12, s38
v_xor_b32 v13, v12, v13
v_add_u32 v16, v15, s38
v_xor_b32 v16, v15, v16
v_add_u32 v18, v17, s38
v_xor_b32 v18, v17, v18
// Computing GR Offset for MXSA
v_lshrrev_b32 v25, 0x4, v[vgprSerial]              // MXSA: groupId = serial / 16, threadId = serial % 16
v_and_b32 v19, 0xf, v[vgprSerial]                  // MXSA: groupId = serial / 16, threadId = serial % 16
s_lshl_b32 s38, s[sgprScaleGroupSpanMXSA], 0       // *= bpe (1)
v_mul_lo_u32 v25, s38, v25                         // Apply scaleMXSA stride to each group
v_lshlrev_b32 v19, 0x4, v19                        // Scale by load width for each thread in group
v_add_u32 v19, v19, v25                            // Final offset calc
// Computing GR Offset for MXSB
v_lshrrev_b32 v25, 0x4, v[vgprSerial]              // MXSB: groupId = serial / 16, threadId = serial % 16
v_and_b32 v22, 0xf, v[vgprSerial]                  // MXSB: groupId = serial / 16, threadId = serial % 16
s_lshl_b32 s38, s[sgprScaleGroupSpanMXSB], 0       // *= bpe (1)
v_mul_lo_u32 v25, s38, v25                         // Apply scaleMXSB stride to each group
v_lshlrev_b32 v22, 0x4, v22                        // Scale by load width for each thread in group
v_add_u32 v22, v22, v25                            // Final offset calc
/* LR Offset Calculation for Scale Tensors */
v_lshrrev_b32 v25, 0x6, v[vgprSerial]              // scale: waveId
v_and_b32 v26, 3, v25                              // scaleMXSA: waveId % 2
s_mov_b32 s38, 256                                 // scaleMXSA: scale region
v_mul_lo_u32 v20, s38, v26                         // scaleMXSA: partition offset
v_lshrrev_b32 v26, 2, v25                          // scaleMXSB: waveId / numWavesM
s_mov_b32 s38, 768                                 // scaleMXSB: scale region
v_mul_lo_u32 v23, s38, v26                         // scaleMXSB: partition offset
v_and_b32 v25, v[vgprSerial], 63                   // scale: laneId
v_lshlrev_b32 v25, 0x2, v25                        // scale: laneId * 4
v_add_u32 v20, v25, v20                            // scaleA: lrOffset = laneId * 4
v_add_u32 v23, v25, v23                            // scaleB: lrOffset = laneId * 4
s_mov_b32 s38, 0xe000                              // scale: LDS offset for A scale
v_add_u32 v20, v20, s38                            // scaleA: +=LDS offset
s_mov_b32 s38, 0xf000                              // scale: LDS offset for B scale
v_add_u32 v23, v23, s38                            // scaleB: +=LDS offset
s_mov_b32 s38, 65536                               // scale: total LDS size for swap
v_add_u32 v21, v20, s38                            // scaleMXSA: LR swap
v_xor_b32 v21, v20, v21                            // scaleMXSA: LR swap
v_add_u32 v24, v23, s38                            // scaleMXSB: LR swap
v_xor_b32 v24, v23, v24                            // scaleMXSB: LR swap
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
// Agprs used for D mma tile 0: [0, 1, 2, 3]
// Agprs used for D mma tile 1: [4, 5, 6, 7]
// Agprs used for D mma tile 2: [8, 9, 10, 11]
// Agprs used for D mma tile 3: [12, 13, 14, 15]
// Agprs used for D mma tile 4: [16, 17, 18, 19]
// Agprs used for D mma tile 5: [20, 21, 22, 23]
// Agprs used for D mma tile 6: [24, 25, 26, 27]
// Agprs used for D mma tile 7: [28, 29, 30, 31]
// Agprs used for D mma tile 8: [32, 33, 34, 35]
// Agprs used for D mma tile 9: [36, 37, 38, 39]
// Agprs used for D mma tile 10: [40, 41, 42, 43]
// Agprs used for D mma tile 11: [44, 45, 46, 47]
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // K < DepthU? skip prefetch GR to initC
s_cbranch_scc1 label_SkipPreloopGR                 // K < DepthU: skip prefetch GR, still run initC
/* PRELOOP start */
/* split5998: COL16_4R16 global offset, original LDS lane map */
v_mov_b32 v163, 838861
v_mul_hi_u32 v160, v163, v8
v_mov_b32 v163, 5120
v_mul_lo_u32 v161, v163, v160
v_sub_u32 v161, v8, v161
v_lshrrev_b32 v162, 4, v160
v_mov_b32 v163, 81920
v_mul_lo_u32 v162, v163, v162
v_and_b32 v163, 15, v160
v_lshlrev_b32 v163, 4, v163
v_lshrrev_b32 v161, 4, v161
v_lshlrev_b32 v161, 8, v161
v_add3_u32 v8, v162, v163, v161
/* split5998: COL16_4R16 global offset, original LDS lane map */
v_mov_b32 v163, 838861
v_mul_hi_u32 v160, v163, v9
v_mov_b32 v163, 5120
v_mul_lo_u32 v161, v163, v160
v_sub_u32 v161, v9, v161
v_lshrrev_b32 v162, 4, v160
v_mov_b32 v163, 81920
v_mul_lo_u32 v162, v163, v162
v_and_b32 v163, 15, v160
v_lshlrev_b32 v163, 4, v163
v_lshrrev_b32 v161, 4, v161
v_lshlrev_b32 v161, 8, v161
v_add3_u32 v9, v162, v163, v161

/* partition=0 subIterK=0 */
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 16256
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:2048 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 17280
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:2048 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2048
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], s13 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3072
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], s13 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 18304
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], s13 offen offset:2048 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 19328
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], s13 offen offset:2048 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 3, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 16256
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8192
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 20352
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 5, i= 0
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v19, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v22, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 s[sgprSrdA], s[sgprSrdA], 4096            // A: advance SRD by 256 bytes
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
v_accvgpr_write acc32, 0                           // initD zero-src v32
v_accvgpr_write acc33, 0                           // initD zero-src v33
v_accvgpr_write acc34, 0                           // initD zero-src v34
v_accvgpr_write acc35, 0                           // initD zero-src v35
v_accvgpr_write acc36, 0                           // initD zero-src v36
v_accvgpr_write acc37, 0                           // initD zero-src v37
v_accvgpr_write acc38, 0                           // initD zero-src v38
v_accvgpr_write acc39, 0                           // initD zero-src v39
v_accvgpr_write acc40, 0                           // initD zero-src v40
v_accvgpr_write acc41, 0                           // initD zero-src v41
v_accvgpr_write acc42, 0                           // initD zero-src v42
v_accvgpr_write acc43, 0                           // initD zero-src v43
v_accvgpr_write acc44, 0                           // initD zero-src v44
v_accvgpr_write acc45, 0                           // initD zero-src v45
v_accvgpr_write acc46, 0                           // initD zero-src v46
v_accvgpr_write acc47, 0                           // initD zero-src v47
s_nop 1                                            // wait for vgpr before matrix inst
v_mfma_i32_32x32x16_i8 acc[0:15], acc[32:33], acc[32:33], 0 // initD: [0:15]
v_mfma_i32_32x32x16_i8 acc[16:31], acc[32:33], acc[32:33], 0 // initD: [16:31]
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // K < DepthU? initC done, run tail only
s_cbranch_scc0 label_NoBranch_12                   // Only branch on scc1
// K < DepthU: jump to tail loop (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipToEnd, 4                  // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipToEnd
label_NoBranch_12:

/* PLSIN: precompute fused full-tile eligibility -> PostLoopFusedStore */

/* PLSIN guard-hoist: fold no-tail into PostLoopFusedStore (pre-loop shadow) */
s_and_b32 s38, s[sgprSizesSum+0], 255              // bad = SizesSum %% DepthU (0 => NLL terminal, no tail)

/* PLSIN guard-hoist: fold beta==0 into PostLoopFusedStore (pre-loop shadow) */
s_or_b32 s38, s[sgprBeta+0], s38                   // bad |= Beta[0] (beta != 0 -> not fused)

/* PLSIN guard-hoist: runtime AddressScaleAlphaVec -> PLAIN NLL */
s_and_b32 s56, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s56, 2                                // ArgType == 2 uses external epilogue struct
s_cbranch_scc1 label_LoadExternalAddressScaleAlphaVec
s_load_dword s[sgprPostLoopFusedStore], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xb0
s_load_dword s39, s[sgprKernArgAddress:sgprKernArgAddress+1], 0xb4
s_branch label_LoadAddressScaleAlphaVecDone
label_LoadExternalAddressScaleAlphaVec:
s_load_dword s[sgprPostLoopFusedStore], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xd8
s_load_dword s39, s[sgprKernArgAddress:sgprKernArgAddress+1], 0xdc
label_LoadAddressScaleAlphaVecDone:
s_waitcnt lgkmcnt(0)                               // wait for runtime AddressScaleAlphaVec
s_or_b32 s38, s[sgprPostLoopFusedStore], s38       // bad |= AddressScaleAlphaVec[0]
s_or_b32 s38, s39, s38                             // bad |= AddressScaleAlphaVec[1] (non-null -> plain)

/* PLSIN guard-hoist: runtime AddressBias -> PLAIN NLL */
s_and_b32 s56, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s56, 2                                // ArgType == 2 uses external epilogue struct
s_cbranch_scc1 label_LoadExternalAddressBias
s_load_dword s[sgprPostLoopFusedStore], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xb8
s_load_dword s39, s[sgprKernArgAddress:sgprKernArgAddress+1], 0xbc
s_branch label_LoadAddressBiasDone
label_LoadExternalAddressBias:
s_load_dword s[sgprPostLoopFusedStore], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xe0
s_load_dword s39, s[sgprKernArgAddress:sgprKernArgAddress+1], 0xe4
label_LoadAddressBiasDone:
s_waitcnt lgkmcnt(0)                               // wait for runtime AddressBias
s_or_b32 s38, s[sgprPostLoopFusedStore], s38       // bad |= AddressBias[0]
s_or_b32 s38, s39, s38                             // bad |= AddressBias[1] (non-null -> plain)
s_or_b32 s38, s[sgprStreamKLocalStart], s38        // bad |= StreamKLocalStart (not start -> split contributor, not fused)
v_readfirstlane_b32 s56, v1                        // ItersPerTile const -> sgpr
s_cmp_lg_u32 s[sgprStreamKLocalEnd], s56           // wg did not finish this tile ?
s_cselect_b32 s38, 1, s38                          // bad |= (not finish) -> split contributor, not fused
s_cmp_eq_u32 s38, 0                                // every folded sub-guard passed ?
s_cselect_b32 s[sgprPostLoopFusedStore], 1, 0      // tentatively fuse-eligible

/* PLSIN guard-hoist: fold alpha==1 into PostLoopFusedStore */
s_cmp_eq_u32 s[sgprAlpha], 1.0                     // Alpha == 1.0 ?
s_cselect_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], 0 // alpha != 1 -> not fused

/* PLSIN guard-hoist: fold full-tile M (WorkGroup0 < SizeX / 128) into PostLoopFusedStore */
s_lshr_b32 s39, s[sgprSizeI], 7                    // s39 = s[sgprSizeI] / 128
s_cmp_lt_u32 s[sgprWorkGroup0], s39                // full-tile in M ?
s_cselect_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], 0 // partial M tile -> not fused

/* PLSIN guard-hoist: fold full-tile N (WorkGroup1 < SizeX / 96) into PostLoopFusedStore */
s_mul_hi_u32 s57, s[sgprSizeJ], 89478486           // STATIC_DIV: divisor=96
s_mul_i32 s56, s[sgprSizeJ], 89478486              // tmp = dividend * magic
s_lshr_b64 s[56:57], s[56:57], 33                  // tmp = (dividend * magic) >> shift
s_mov_b32 s39, s56                                 // quotient
s_cmp_lt_u32 s[sgprWorkGroup1], s39                // full-tile in N ?
s_cselect_b32 s[sgprPostLoopFusedStore], s[sgprPostLoopFusedStore], 0 // partial N tile -> not fused
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[28:31], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v10 offset:2048             // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v12 offset:2048             // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[4, 0] subIterK=0 read=0
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[4, 0] subIterK=0 read=1
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[5, 0] subIterK=0 read=0
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[5, 0] subIterK=0 read=1
ds_read_b32 v25, v20 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v27, v23 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
ds_read_b32 v156, v23 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
ds_read_b32 v157, v23 offset:512                   // scaleMXSB[group2,K=0]: load 4B from LDS
s_cmp_le_u32 s[sgprLoopCounterL], 1                // LoopCounter LE 1?
s_cbranch_scc0 label_NoBranch_8                    // Only branch on scc1
// skip to NLL (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipToNLL, 4                  // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipToNLL
label_NoBranch_8:
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2048
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], s13 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3072
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], s13 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8192
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 2, i= 0
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v19, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v22, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 16256
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:2048 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 17280
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:2048 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 18304
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], s13 offen offset:2048 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 19328
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], s13 offen offset:2048 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 3, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 16256
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 20352
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 5, i= 0
s_cmp_le_u32 s[sgprLoopCounterL], 2                // LoopCounter LE 2?
s_cbranch_scc0 label_NoBranch_10                   // Only branch on scc1
// skip to NGLL (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipToNGLL, 4                 // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipToNGLL
label_NoBranch_10:
/* PRELOOP end */
/* MAINLOOP */
.align 16
label_LoopBeginL:
/* MAINLOOP_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[60:67], acc[0:3], v25, v27 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(16)                                // Wait GR (per-subIterK): A=4 B=6 SA=1 SB=1
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:16384            // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:16384            // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v10 offset:18432            // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:18432            // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[124:127], v15 offset:16384          // SubtileB[2, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[68:75], acc[8:11], v25, v27 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_add_u32 s[sgprSrdA], s[sgprSrdA], 4096            // A: advance SRD by 256 bytes
ds_read_b128 v[128:131], v17 offset:16384          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[76:83], acc[16:19], v25, v156 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[132:135], v15 offset:18432          // SubtileB[3, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[84:91], acc[24:27], v25, v156 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
ds_read_b128 v[136:139], v17 offset:18432          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[92:99], acc[32:35], v25, v157 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=0] * B[4,K=0]
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
ds_read_b128 v[140:143], v15 offset:20480          // SubtileB[4, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[100:107], acc[40:43], v25, v157 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=0] * B[5,K=0]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
ds_read_b128 v[144:147], v17 offset:20480          // SubtileB[4, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[60:67], acc[4:7], v25, v27 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
ds_read_b128 v[148:151], v15 offset:22528          // SubtileB[5, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[68:75], acc[12:15], v25, v27 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[152:155], v17 offset:22528          // SubtileB[5, 1] subIterK=0 read=1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2048
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[76:83], acc[20:23], v25, v156 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=0] * B[2,K=0]
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], s13 offen offset:0 lds // grBaseId = 2, i= 0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[84:91], acc[28:31], v25, v156 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=0] * B[3,K=0]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3072
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[92:99], acc[36:39], v25, v157 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=0] * B[4,K=0]
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], s13 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8192
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 2, i= 0
/* Scale SRD update: MXSA += 256 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 256      // MXSA: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v19, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[100:107], acc[44:47], v25, v157 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=0] * B[5,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[44:51], v[108:115], acc[0:3], v25, v27 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(15)                                // Wait GR (per-subIterK): A=4 B=6 SA=1 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v20, v20, v21
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v23, v23, v24
ds_read_b128 v[28:31], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v10 offset:2048             // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v12 offset:2048             // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[4, 0] subIterK=0 read=0
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[44:51], v[116:123], acc[8:11], v25, v27 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[4, 0] subIterK=0 read=1
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[44:51], v[124:131], acc[16:19], v25, v156 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[5, 0] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[44:51], v[132:139], acc[24:27], v25, v156 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[5, 0] subIterK=0 read=1
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[44:51], v[140:147], acc[32:35], v25, v157 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=1] * B[4,K=1]
buffer_load_dwordx4 v22, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
ds_read_b32 v26, v20 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[44:51], v[148:155], acc[40:43], v25, v157 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=1] * B[5,K=1]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 16256
ds_read_b32 v158, v23 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[52:59], v[108:115], acc[4:7], v25, v27 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:2048 lds // grBaseId = 4, i= 0
ds_read_b32 v159, v23 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[52:59], v[116:123], acc[12:15], v25, v27 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
ds_read_b32 v160, v23 offset:512                   // scaleMXSB[group2,K=0]: load 4B from LDS
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 17280
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[52:59], v[124:131], acc[20:23], v25, v156 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=1] * B[2,K=1]
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:2048 lds // grBaseId = 4, i= 1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[52:59], v[132:139], acc[28:31], v25, v156 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=1] * B[3,K=1]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 18304
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[52:59], v[140:147], acc[36:39], v25, v157 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=1] * B[4,K=1]
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], s13 offen offset:2048 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 19328
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], s13 offen offset:2048 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 3, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 16256
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 20352
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 5, i= 0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[52:59], v[148:155], acc[44:47], v25, v157 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=1] * B[5,K=1]
/* MAINLOOP_C0 end */
s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], 1 // dec counterL (copy 0)
s_cmp_eq_u32 s[sgprLoopCounterL], 2                // counterL == 2? (copy 0 exit)
s_cbranch_scc0 label_NoBranch_14                   // Only branch on scc1
// copy 0 exit → NGLL_C0 (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_ExitC0, 4                     // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_ExitC0
label_NoBranch_14:
/* MAINLOOP_C1 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[60:67], acc[0:3], v26, v158 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(16)                                // Wait GR (per-subIterK): A=4 B=6 SA=1 SB=1
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:16384            // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:16384            // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v10 offset:18432            // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:18432            // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[124:127], v15 offset:16384          // SubtileB[2, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[68:75], acc[8:11], v26, v158 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_add_u32 s[sgprSrdA], s[sgprSrdA], 4096            // A: advance SRD by 256 bytes
ds_read_b128 v[128:131], v17 offset:16384          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[76:83], acc[16:19], v26, v159 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[132:135], v15 offset:18432          // SubtileB[3, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[84:91], acc[24:27], v26, v159 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
ds_read_b128 v[136:139], v17 offset:18432          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[92:99], acc[32:35], v26, v160 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=0] * B[4,K=0]
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
ds_read_b128 v[140:143], v15 offset:20480          // SubtileB[4, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[100:107], acc[40:43], v26, v160 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=0] * B[5,K=0]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
ds_read_b128 v[144:147], v17 offset:20480          // SubtileB[4, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[60:67], acc[4:7], v26, v158 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
ds_read_b128 v[148:151], v15 offset:22528          // SubtileB[5, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[68:75], acc[12:15], v26, v158 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[152:155], v17 offset:22528          // SubtileB[5, 1] subIterK=0 read=1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2048
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[76:83], acc[20:23], v26, v159 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=0] * B[2,K=0]
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], s13 offen offset:0 lds // grBaseId = 2, i= 0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[84:91], acc[28:31], v26, v159 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=0] * B[3,K=0]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3072
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[92:99], acc[36:39], v26, v160 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=0] * B[4,K=0]
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], s13 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8192
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 2, i= 0
/* Scale SRD update: MXSA += 256 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 256      // MXSA: advance SRD by 256 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v19, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[100:107], acc[44:47], v26, v160 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=0] * B[5,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[44:51], v[108:115], acc[0:3], v26, v158 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(15)                                // Wait GR (per-subIterK): A=4 B=6 SA=1 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v20, v20, v21
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v23, v23, v24
ds_read_b128 v[28:31], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v10 offset:2048             // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v12 offset:2048             // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[4, 0] subIterK=0 read=0
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[44:51], v[116:123], acc[8:11], v26, v158 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[4, 0] subIterK=0 read=1
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[44:51], v[124:131], acc[16:19], v26, v159 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[5, 0] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[44:51], v[132:139], acc[24:27], v26, v159 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[5, 0] subIterK=0 read=1
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[44:51], v[140:147], acc[32:35], v26, v160 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=1] * B[4,K=1]
buffer_load_dwordx4 v22, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
ds_read_b32 v25, v20 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[44:51], v[148:155], acc[40:43], v26, v160 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=1] * B[5,K=1]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 16256
ds_read_b32 v27, v23 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[52:59], v[108:115], acc[4:7], v26, v158 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:2048 lds // grBaseId = 4, i= 0
ds_read_b32 v156, v23 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[52:59], v[116:123], acc[12:15], v26, v158 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
ds_read_b32 v157, v23 offset:512                   // scaleMXSB[group2,K=0]: load 4B from LDS
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 17280
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[52:59], v[124:131], acc[20:23], v26, v159 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=1] * B[2,K=1]
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:2048 lds // grBaseId = 4, i= 1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[52:59], v[132:139], acc[28:31], v26, v159 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=1] * B[3,K=1]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 18304
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[52:59], v[140:147], acc[36:39], v26, v160 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=1] * B[4,K=1]
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], s13 offen offset:2048 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 19328
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], s13 offen offset:2048 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 3, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 16256
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 20352
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 5, i= 0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[52:59], v[148:155], acc[44:47], v26, v160 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=1] * B[5,K=1]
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
s_cbranch_scc1 label_NoBranch_16                   // Only branch on scc0
// not eligible -> not fused (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_NGLL_C1_PlainNGLL, 4          // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_NGLL_C1_PlainNGLL
label_NoBranch_16:
/* NGLL_C1_PostLoopInitInNGLL */
/* NGLL_C1_INIT start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[60:67], acc[0:3], v25, v27 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
/* computeStoreVgprs */
v_lshrrev_b32 v165, 6, v[vgprSerial]               // 165 = Serial / 64
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:16384            // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:16384            // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v10 offset:18432            // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:18432            // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[124:127], v15 offset:16384          // SubtileB[2, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[68:75], acc[8:11], v25, v27 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
v_lshrrev_b32 v166, 2, v165                        // 166 = 165 / 4
s_mov_b32 s38, 96                                  // wave coordination offset 1
s_add_u32 s[sgprSrdA], s[sgprSrdA], 4096            // A: advance SRD by 256 bytes
ds_read_b128 v[128:131], v17 offset:16384          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[76:83], acc[16:19], v25, v156 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
v_mul_lo_u32 v162, s38, v166                       // wave coordination offset 1
v_and_b32 v166, 15, v[vgprSerial]                  // v166 = v[vgprSerial] % 16
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[132:135], v15 offset:18432          // SubtileB[3, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[84:91], acc[24:27], v25, v156 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
v_add_lshl_u32 v162, v166, v162, 0                 // coordination 1 = vwB *(wave_id1 + tid1)
v_mul_lo_u32 v163, v162, s[sgprStrideC1J]          //  offset 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
ds_read_b128 v[136:139], v17 offset:18432          // SubtileB[3, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[92:99], acc[32:35], v25, v157 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=0] * B[4,K=0]
v_mul_lo_u32 v164, v162, s[sgprStrideD1J]          //  offset 1
v_and_b32 v166, 3, v165                            // v166 = v165 % 4
/* Emit code to swap B GR m0 offsets */
ds_read_b128 v[140:143], v15 offset:20480          // SubtileB[4, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[100:107], acc[40:43], v25, v157 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=0] * B[5,K=0]
v_lshlrev_b32 v166, 5, v166                        // wave coordination offset 0
v_and_b32 v161, 63, v[vgprSerial]                  // v161 = v[vgprSerial] % 64
/* Scale SRD update: MXSA += 256 */
ds_read_b128 v[144:147], v17 offset:20480          // SubtileB[4, 1] subIterK=0 read=1
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 256      // MXSA: advance SRD by 256 bytes
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[60:67], acc[4:7], v25, v27 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
v_lshrrev_b32 v161, 4, v161                        // 161 = 161 / 16
v_lshlrev_b32 v161, 2, v161                        // thread0 * continuous_output
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
ds_read_b128 v[148:151], v15 offset:22528          // SubtileB[5, 1] subIterK=0 read=0
/* Emit code to swap MXSA GR m0 offsets */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[68:75], acc[12:15], v25, v27 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
v_add_lshl_u32 v161, v166, v161, 0                 // coordination 0 = vwA *(wave_id0 + tid0)
s_mul_i32 s38, 128, s[sgprWorkGroup0]              // wgp0 * MT0
ds_read_b128 v[152:155], v17 offset:22528          // SubtileB[5, 1] subIterK=0 read=1
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[76:83], acc[20:23], v25, v156 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=0] * B[2,K=0]
v_add_u32 v161, s38, v161                          // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
s_mul_i32 s38, 96, s[sgprWorkGroup1]               // wgp1 * MT1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[84:91], acc[28:31], v25, v156 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=0] * B[3,K=0]
v_add_u32 v162, s38, v162                          // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[92:99], acc[36:39], v25, v157 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=0] * B[4,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[100:107], acc[44:47], v25, v157 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=0] * B[5,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[44:51], v[108:115], acc[0:3], v25, v27 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v20, v20, v21
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v23, v23, v24
ds_read_b128 v[28:31], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v10 offset:2048             // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v12 offset:2048             // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[4, 0] subIterK=0 read=0
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[44:51], v[116:123], acc[8:11], v25, v27 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[4, 0] subIterK=0 read=1
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[44:51], v[124:131], acc[16:19], v25, v156 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[5, 0] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[44:51], v[132:139], acc[24:27], v25, v156 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
s_barrier                                          // Barrier
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[5, 0] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[44:51], v[140:147], acc[32:35], v25, v157 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=1] * B[4,K=1]
ds_read_b32 v26, v20 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[44:51], v[148:155], acc[40:43], v25, v157 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=1] * B[5,K=1]
ds_read_b32 v158, v23 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[52:59], v[108:115], acc[4:7], v25, v27 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
ds_read_b32 v159, v23 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[52:59], v[116:123], acc[12:15], v25, v27 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
ds_read_b32 v160, v23 offset:512                   // scaleMXSB[group2,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[52:59], v[124:131], acc[20:23], v25, v156 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=1] * B[2,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[52:59], v[132:139], acc[28:31], v25, v156 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=1] * B[3,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[52:59], v[140:147], acc[36:39], v25, v157 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=1] * B[4,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[52:59], v[148:155], acc[44:47], v25, v157 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=1] * B[5,K=1]
/* NGLL_C1_INIT end */
s_branch label_NGLL_C1_PostInitNGLL                // PostLoopStoreInNll: PostLoopInitInNGLL done, skip plainNGLL
label_NGLL_C1_PlainNGLL:
/* NGLL_C1 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[60:67], acc[0:3], v25, v27 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:16384            // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:16384            // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v10 offset:18432            // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:18432            // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[124:127], v15 offset:16384          // SubtileB[2, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[68:75], acc[8:11], v25, v27 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_add_u32 s[sgprSrdA], s[sgprSrdA], 4096            // A: advance SRD by 256 bytes
ds_read_b128 v[128:131], v17 offset:16384          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[76:83], acc[16:19], v25, v156 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[132:135], v15 offset:18432          // SubtileB[3, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[84:91], acc[24:27], v25, v156 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
ds_read_b128 v[136:139], v17 offset:18432          // SubtileB[3, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[92:99], acc[32:35], v25, v157 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=0] * B[4,K=0]
/* Emit code to swap B GR m0 offsets */
ds_read_b128 v[140:143], v15 offset:20480          // SubtileB[4, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[100:107], acc[40:43], v25, v157 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=0] * B[5,K=0]
/* Scale SRD update: MXSA += 256 */
ds_read_b128 v[144:147], v17 offset:20480          // SubtileB[4, 1] subIterK=0 read=1
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 256      // MXSA: advance SRD by 256 bytes
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[60:67], acc[4:7], v25, v27 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
ds_read_b128 v[148:151], v15 offset:22528          // SubtileB[5, 1] subIterK=0 read=0
/* Emit code to swap MXSA GR m0 offsets */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[68:75], acc[12:15], v25, v27 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[152:155], v17 offset:22528          // SubtileB[5, 1] subIterK=0 read=1
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[76:83], acc[20:23], v25, v156 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=0] * B[2,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[84:91], acc[28:31], v25, v156 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=0] * B[3,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[92:99], acc[36:39], v25, v157 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=0] * B[4,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[100:107], acc[44:47], v25, v157 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=0] * B[5,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[44:51], v[108:115], acc[0:3], v25, v27 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v20, v20, v21
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v23, v23, v24
ds_read_b128 v[28:31], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v10 offset:2048             // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v12 offset:2048             // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[4, 0] subIterK=0 read=0
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[44:51], v[116:123], acc[8:11], v25, v27 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[4, 0] subIterK=0 read=1
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[44:51], v[124:131], acc[16:19], v25, v156 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[5, 0] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[44:51], v[132:139], acc[24:27], v25, v156 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
s_barrier                                          // Barrier
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[5, 0] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[44:51], v[140:147], acc[32:35], v25, v157 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=1] * B[4,K=1]
ds_read_b32 v26, v20 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[44:51], v[148:155], acc[40:43], v25, v157 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=1] * B[5,K=1]
ds_read_b32 v158, v23 offset:0                     // scaleMXSB[group0,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[52:59], v[108:115], acc[4:7], v25, v27 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
ds_read_b32 v159, v23 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[52:59], v[116:123], acc[12:15], v25, v27 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
ds_read_b32 v160, v23 offset:512                   // scaleMXSB[group2,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[52:59], v[124:131], acc[20:23], v25, v156 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=1] * B[2,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[52:59], v[132:139], acc[28:31], v25, v156 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=1] * B[3,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[52:59], v[140:147], acc[36:39], v25, v157 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=1] * B[4,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[52:59], v[148:155], acc[44:47], v25, v157 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=1] * B[5,K=1]
/* NGLL_C1 end */
label_NGLL_C1_PostInitNGLL:
/* NLL_C1 */

/* PostLoopStoreInNll front guard: FUSED iff (no tail) && beta==0 && full-tile, else PLAIN */

/* Fused-store guard: FULL eligibility hoisted (no-tail && beta==0 && full-tile(M,N) && SK-owner && alpha==1 && SAV==null) -> PostLoopFusedStore, else -> label_NLL_C1_PlainNLL */
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 1          // fused guard: hoisted full eligibility == 1?
s_cbranch_scc1 label_NoBranch_18                   // Only branch on scc0
// not eligible -> not fused (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_NLL_C1_PlainNLL, 4            // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_NLL_C1_PlainNLL
label_NoBranch_18:
/* NLL_C1_FUSED start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[60:67], acc[0:3], v26, v158 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
.set sgprSrdD, 72
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:16384            // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:16384            // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v10 offset:18432            // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:18432            // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[124:127], v15 offset:16384          // SubtileB[2, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[68:75], acc[8:11], v26, v158 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_nop 1                                            // alpha >= numSgprPreload, wait for kern args before
ds_read_b128 v[128:131], v17 offset:16384          // SubtileB[2, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[76:83], acc[16:19], v26, v159 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
ds_read_b128 v[132:135], v15 offset:18432          // SubtileB[3, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[84:91], acc[24:27], v26, v159 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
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
ds_read_b128 v[136:139], v17 offset:18432          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[92:99], acc[32:35], v26, v160 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=0] * B[4,K=0]
s_mov_b32 s[sgprSrdD+2], BufferOOB
ds_read_b128 v[140:143], v15 offset:20480          // SubtileB[4, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[100:107], acc[40:43], v26, v160 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=0] * B[5,K=0]
s_mov_b32 s[sgprSrdD+3], Srd127_96                 // Set bits 127_96 in post-loop SRD
ds_read_b128 v[144:147], v17 offset:20480          // SubtileB[4, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[60:67], acc[4:7], v26, v158 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]

ds_read_b128 v[148:151], v15 offset:22528          // SubtileB[5, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[68:75], acc[12:15], v26, v158 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]

ds_read_b128 v[152:155], v17 offset:22528          // SubtileB[5, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[76:83], acc[20:23], v26, v159 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=0] * B[2,K=0]
s_mul_i32 s78, MT1, s[sgprWorkGroup1]              // <- wg1*MT1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[84:91], acc[28:31], v26, v159 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=0] * B[3,K=0]
s_mul_hi_u32 s77, s78, s[sgprStrideD1J]            // ScaleD s78 by Stride
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[92:99], acc[36:39], v26, v160 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=0] * B[4,K=0]
s_mul_i32 s76, s78, s[sgprStrideD1J]               // ScaleD s78 by Stride
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[100:107], acc[44:47], v26, v160 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=0] * B[5,K=0]
s_lshl_b64 s[76:77], s[76:77], 1                   // scale by bpe
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[44:51], v[108:115], acc[0:3], v26, v158 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s76        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s77       // add hi to SRD
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[44:51], v[116:123], acc[8:11], v26, v158 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]

/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v20, v20, v21
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[52:59], v[108:115], acc[4:7], v26, v158 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v23, v23, v24
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[52:59], v[116:123], acc[12:15], v26, v158 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
/* NLL_C1_FUSED end */
/* PostLoopStoreInNll 4d-3a: beta0/NonEdge D store inside FUSED NLL */
.set vgprValuC, 168
.set sgprAddressScaleA, 40
.set sgprAddressScaleB, 42
.set sgprAddressScaleAlphaVec, 56
.set sgprAddressBias, 60
.set sgprBiasType, 62
.set sgprBiasStride, 63
.set sgpractivationAlpha, 64
.set sgpractivationBeta, 65
.set sgprActivationType, 66
/* Check if custom structure pointer is null */
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s38, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalEpilogueStruct    // branch if ArgType == 2
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 160 // 160
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 176 // 176
s_load_dwordx4 s[60:63], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_load_dwordx2 s[64:65], s[sgprKernArgAddress:sgprKernArgAddress+1], 200 // 200
s_load_dword s66, s[sgprKernArgAddress:sgprKernArgAddress+1], 208 // 208
s_branch label_LoadExternalEpilogueStructEnd
label_LoadExternalEpilogueStruct:
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 216 // 216
s_load_dwordx4 s[60:63], s[sgprKernArgAddress:sgprKernArgAddress+1], 224 // 224
s_load_dwordx2 s[64:65], s[sgprKernArgAddress:sgprKernArgAddress+1], 256 // 256
s_load_dword s66, s[sgprKernArgAddress:sgprKernArgAddress+1], 264 // 264
label_LoadExternalEpilogueStructEnd:
s_cmp_eq_u32 s38, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadDFused1
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmLoadDFused1
label_StridedBatchedGemmLoadDFused1:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s77, s[sgprWorkGroup2], s[sgprStrideDK] // ScaleD s[sgprWorkGroup2] by Stride
s_mul_i32 s76, s[sgprWorkGroup2], s[sgprStrideDK]  // ScaleD s[sgprWorkGroup2] by Stride
s_lshl_b64 s[76:77], s[76:77], 1                   // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s76        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s77       // add hi to SRD
s_branch label_GeneralBatchedGemmLoadDFused1_End
label_GeneralBatchedGemmLoadDFused1:  /// Computing the Batch Matrix's base address for General Batched GEMM
s_mul_i32 s76, 8, s[sgprWorkGroup2]                // Compute stride in bytes into Pointer Array
s_add_u32 s76, s76, s[sgprAddressD+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s77, s[sgprAddressD+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[76:77], s[76:77], 0               // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for the Matrix Address Load from the Pointer Array
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s76        // Offsetting within the Batch Matrix [Lower half of address]
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s77       // Offsetting within the Batch Matrix [Higher half of address]
s_load_dwordx2 s[76:77], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xd4 // Load batchOffsetD from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s76        // Add matrix address to SRD (low)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s77       // Add matrix address to SRD (high)
label_GeneralBatchedGemmLoadDFused1_End:  /// End of label GeneralBatchedGemmLoadDFused1

.set sgprSrdBias, 76
s_waitcnt 0                                        // PostLoopStoreInNll: drain NLL DS/global traffic before fused store
/* PostLoopStoreInNll init-hoist: reuse coord0/1/coutRowPtrD from PostLoopInitInNGLL */

/* PLSIN numIter<PGR: refill hoisted store coords when NGLL was skipped */
s_lshr_b32 s38, s[sgprSizesSum+0], 0x8             // numIter = SizesSum / DepthU
s_cmp_ge_u32 s38, 2                                // numIter >= PGR? (NGLL ran -> hoisted coords valid)
s_cbranch_scc1 label_PLSIN_coordsValid             // coords already computed by NGLL init-hoist -> skip recompute
/* computeStoreVgprs */
v_lshrrev_b32 v165, 6, v[vgprSerial]               // 165 = Serial / 64
v_lshrrev_b32 v166, 2, v165                        // 166 = 165 / 4
s_mov_b32 s38, 96                                  // wave coordination offset 1
v_mul_lo_u32 v162, s38, v166                       // wave coordination offset 1
v_and_b32 v166, 15, v[vgprSerial]                  // v166 = v[vgprSerial] % 16
v_add_lshl_u32 v162, v166, v162, 0                 // coordination 1 = vwB *(wave_id1 + tid1)
v_mul_lo_u32 v163, v162, s[sgprStrideC1J]          //  offset 1
v_mul_lo_u32 v164, v162, s[sgprStrideD1J]          //  offset 1
v_and_b32 v166, 3, v165                            // v166 = v165 % 4
v_lshlrev_b32 v166, 5, v166                        // wave coordination offset 0
v_and_b32 v161, 63, v[vgprSerial]                  // v161 = v[vgprSerial] % 64
v_lshrrev_b32 v161, 4, v161                        // 161 = 161 / 16
v_lshlrev_b32 v161, 2, v161                        // thread0 * continuous_output
v_add_lshl_u32 v161, v166, v161, 0                 // coordination 0 = vwA *(wave_id0 + tid0)
s_mul_i32 s38, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_add_u32 v161, s38, v161                          // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
s_mul_i32 s38, 96, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v162, s38, v162                          // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1
label_PLSIN_coordsValid:

/******************************************/
/* Global Write Elements                  */
/******************************************/
s_waitcnt lgkmcnt(0)                               // wait for 52 bytes of kern args.
s_add_u32 s38, s[sgprWorkGroup2], 0x1
s_mul_i32 s38, s[sgprBiasStride], s38              // stride * (wg+1)
s_cmp_eq_u32 s38, 0                                // bias stride = 0?
s_cselect_b32 s38, s[sgprSizeI], s38
s_mov_b64 s[sgprSrdBias+0:sgprSrdBias+0+1], s[sgprAddressBias+0:sgprAddressBias+0+1] // init SRD base address
s_mov_b32 s[sgprSrdBias+3], Srd127_96              // Set bits 127_96 in post-loop SRD
s_cmp_eq_u64 s[sgprAddressBias+0:sgprAddressBias+0+1], 0 // AddressBias == 0 (null) ?
s_cselect_b32 s[sgprSrdBias+2], 0, s38             // num_records = (Address == 0) ? 0 : len

label_Load_Biasf32_0:
s_cmpk_lg_u32 s[sgprBiasType], 0                   // BiasType != 0
s_cbranch_scc1 label_Load_Biasbf16_0               // Branch if true

/******************************************/
/* Read vector to LDS                     */
/******************************************/
s_mul_i32 s38, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_add_u32 v165, s38, v[vgprSerial]                 // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x4, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s38, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v167, s38, v165                          // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v167, 0x2, v167                      // Global bias address scaled by BPE
s_mul_i32 s38, 96, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v165, s38, v[vgprSerial]                 // coord 1 = wgp1 * MT1 + thread offset
buffer_load_dword v166, v167, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0 // Load Bias
v_lshlrev_b32 v165, 0x2, v[vgprSerial]             // Local address scaled by BPE
s_barrier                                          // wait for all global loads.
s_waitcnt vmcnt(0)                                 // wait for global load
ds_write_b32 v165, v166 offset:0                   // store bias
s_branch label_Load_Bias_End                       // Branch to load bias end
label_Load_Biasbf16_0:
s_cmpk_lg_u32 s[sgprBiasType], 7                   // BiasType != 7
s_cbranch_scc1 label_Load_Bias_End                 // Branch if true

/******************************************/
/* Read vector to LDS                     */
/******************************************/
s_mul_i32 s38, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_add_u32 v165, s38, v[vgprSerial]                 // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x2, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s38, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v167, s38, v165                          // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v167, 0x1, v167                      // Global bias address scaled by BPE
s_mul_i32 s38, 96, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v165, s38, v[vgprSerial]                 // coord 1 = wgp1 * MT1 + thread offset
buffer_load_short_d16 v166, v167, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0 // Load Bias
v_lshlrev_b32 v165, 0x2, v[vgprSerial]             // Local address scaled by BPE
s_barrier                                          // wait for all global loads.
s_waitcnt vmcnt(0)                                 // wait for global load
v_cvt_f32_bf16 v166, v166 src0_sel:WORD_0          // cvt bf16 to fp32. 
ds_write_b32 v165, v166 offset:0                   // store bias
s_branch label_Load_Bias_End                       // Branch to load bias end
label_Load_Bias_End:

/* hoisted 16bit dwordx4 store lane math (wave-invariant, once per store) */
v_and_b32 v181, 63, v[vgprSerial]                  // lane_id = Serial & (WS-1)
v_lshrrev_b32 v181, 4, v181                        // lane_group = lane_id >> 4
v_lshlrev_b32 v181, 3, v181                        // vgprLaneGroupDelta = lane_group * 8
v_lshrrev_b32 v180, 3, v181                        // lane_group = vgprLaneGroupDelta >> 3
v_and_b32 v180, 1, v180                            // lane_group & 1
v_mul_lo_u32 v180, v180, 24                        // (lane_group&1)*12 rows = permlane16 row-byte delta
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_To_Activation_Gelu_VW4        // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_To_Activation_Relu_VW4        // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_To_Activation_Sigmoid_VW4     // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_To_Activation_Silu_VW4        // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_To_Activation_Clamp_VW4       // Branch if true
label_To_Activation_None_VW4:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_None_VW4, 4        // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Gelu_VW4:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_Gelu_VW4, 4        // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Relu_VW4:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_Relu_VW4, 4        // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Sigmoid_VW4:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_Sigmoid_VW4, 4     // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Silu_VW4:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_Silu_VW4, 4        // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Clamp_VW4:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_Clamp_VW4, 4       // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd
label_ActivationSetPCAddrEnd:
label_GW_B0_GSU1:
label_GW_B0_FD0_GSU1:
label_GW_B0_FD0_VW4_GSU1_Then:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=6 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (2,0,0,0:vw4); (2,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s80, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v167, v161, s80
v_lshlrev_b32 v167, 0x2, v167                      // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[208:211], v167 offset:0             // load Bias
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
ds_read_b128 v[216:219], v167 offset:64            // load Bias
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
/* (d1,vc1,d0,vc0)=(2,0,1,0) */
v_add_lshl_u32 v165, v164, v161, 1                 // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=161, coord0Vgpr=161 (multiple bpe)

/* apply mask, calc new C and issue writes */

/* permlane16 row-byte delta already hoisted out of the batch preamble */

/* 16bit dwordx4: lane_group*8 already hoisted out of the batch preamble */

s_waitcnt lgkmcnt(1)                               // dscnt(1) = 2 - 1 (bias) (interleaved)
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+18:vgprValuC+18+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[184:185], v[170:171]
v_mov_b64 v[186:187], v[172:173]

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 2 (bias) (interleaved)
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+22:vgprValuC+22+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[188:189], v[170:171]
v_mov_b64 v[190:191], v[172:173]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[44:51], v[124:131], acc[16:19], v26, v159 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
v_cvt_pk_bf16_f32 v176, v[vgprValuC+16], v[vgprValuC+17] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+18], v[vgprValuC+19] // sba=0 tt0=0[2:3] -> bf16
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[52:59], v[124:131], acc[20:23], v26, v159 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=1] * B[2,K=1]
v_cvt_pk_bf16_f32 v178, v[vgprValuC+20], v[vgprValuC+21] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+22], v[vgprValuC+23] // sba=1 tt0=0[2:3] -> bf16

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_add_u32 v182, v165, v180                         // adjusted D addr = addrDVgpr + (lane_group&1)*12rows

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N0_end:  /// end of N group blockIdxN=0 (M cbranch target)
v_accvgpr_read_b32 v[vgprValuC+24], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+25], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+26], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+27], acc11          // copy acc to vreg[11]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+26:vgprValuC+26+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[192:193], v[170:171]
v_mov_b64 v[194:195], v[172:173]
v_accvgpr_read_b32 v[vgprValuC+28], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+29], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+30], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+31], acc15          // copy acc to vreg[15]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+30:vgprValuC+30+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[196:197], v[170:171]
v_mov_b64 v[198:199], v[172:173]
s_mul_i32 s80, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s80        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[44:51], v[132:139], acc[24:27], v26, v159 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
v_cvt_pk_bf16_f32 v176, v[vgprValuC+24], v[vgprValuC+25] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+26], v[vgprValuC+27] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v178, v[vgprValuC+28], v[vgprValuC+29] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+30], v[vgprValuC+31] // sba=1 tt0=0[2:3] -> bf16

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */

/* reuse hoisted dwordx4 base in v182 (addrDVgpr=165, N=1) */

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N1_end:  /// end of N group blockIdxN=1 (M cbranch target)
v_accvgpr_read_b32 v[vgprValuC+32], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+33], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+34], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+35], acc19          // copy acc to vreg[19]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+32:vgprValuC+32+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+34:vgprValuC+34+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[200:201], v[170:171]
v_mov_b64 v[202:203], v[172:173]
v_accvgpr_read_b32 v[vgprValuC+36], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+37], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+38], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+39], acc23          // copy acc to vreg[23]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+36:vgprValuC+36+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+38:vgprValuC+38+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[204:205], v[170:171]
v_mov_b64 v[206:207], v[172:173]
s_mul_i32 s80, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s80        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[44:51], v[140:147], acc[32:35], v26, v160 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=1] * B[4,K=1]
v_cvt_pk_bf16_f32 v176, v[vgprValuC+32], v[vgprValuC+33] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+34], v[vgprValuC+35] // sba=0 tt0=0[2:3] -> bf16
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[52:59], v[132:139], acc[28:31], v26, v159 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=1] * B[3,K=1]
v_cvt_pk_bf16_f32 v178, v[vgprValuC+36], v[vgprValuC+37] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+38], v[vgprValuC+39] // sba=1 tt0=0[2:3] -> bf16
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[52:59], v[140:147], acc[36:39], v26, v160 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=1] * B[4,K=1]

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */

/* reuse hoisted dwordx4 base in v182 (addrDVgpr=165, N=2) */

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N2_end:  /// end of N group blockIdxN=2 (M cbranch target)
label_subtile_all_stores_end:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #1 (d1,d0,vc1,vc0) = */
/*    (3,0,0,0:vw4); (3,1,0,0:vw4); (4,0,0,0:vw4); (4,1,0,0:vw4); (5,0,0,0:vw4); (5,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
ds_read_b128 v[208:211], v167 offset:0             // load Bias
/* (d1,vc1,d0,vc0)=(3,0,1,0) */
ds_read_b128 v[216:219], v167 offset:64            // load Bias
/* (d1,vc1,d0,vc0)=(4,0,0,0) */
/* (d1,vc1,d0,vc0)=(4,0,1,0) */
/* (d1,vc1,d0,vc0)=(5,0,0,0) */
/* (d1,vc1,d0,vc0)=(5,0,1,0) */

/* apply mask, calc new C and issue writes */

/* permlane16 row-byte delta already hoisted out of the batch preamble */

/* 16bit dwordx4: lane_group*8 already hoisted out of the batch preamble */

s_waitcnt lgkmcnt(1)                               // dscnt(1) = 2 - 1 (bias) (interleaved)
v_accvgpr_read_b32 v[vgprValuC+16], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+17], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+18], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+19], acc27          // copy acc to vreg[27]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+18:vgprValuC+18+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[184:185], v[170:171]
v_mov_b64 v[186:187], v[172:173]

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 2 (bias) (interleaved)
v_accvgpr_read_b32 v[vgprValuC+20], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+21], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+22], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+23], acc31          // copy acc to vreg[31]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+22:vgprValuC+22+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[188:189], v[170:171]
v_mov_b64 v[190:191], v[172:173]
s_mul_i32 s80, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s80        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[44:51], v[148:155], acc[40:43], v26, v160 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=1] * B[5,K=1]
v_cvt_pk_bf16_f32 v176, v[vgprValuC+16], v[vgprValuC+17] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+18], v[vgprValuC+19] // sba=0 tt0=0[2:3] -> bf16
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[52:59], v[148:155], acc[44:47], v26, v160 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=1] * B[5,K=1]
v_cvt_pk_bf16_f32 v178, v[vgprValuC+20], v[vgprValuC+21] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+22], v[vgprValuC+23] // sba=1 tt0=0[2:3] -> bf16

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */

/* reuse hoisted dwordx4 base in v182 (addrDVgpr=165, N=3) */

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N3_end:  /// end of N group blockIdxN=3 (M cbranch target)
v_accvgpr_read_b32 v[vgprValuC+24], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+25], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+26], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+27], acc35          // copy acc to vreg[35]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+26:vgprValuC+26+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[192:193], v[170:171]
v_mov_b64 v[194:195], v[172:173]
v_accvgpr_read_b32 v[vgprValuC+28], acc36          // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+29], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+30], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+31], acc39          // copy acc to vreg[39]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+30:vgprValuC+30+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[196:197], v[170:171]
v_mov_b64 v[198:199], v[172:173]
s_mul_i32 s80, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s80        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v176, v[vgprValuC+24], v[vgprValuC+25] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+26], v[vgprValuC+27] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v178, v[vgprValuC+28], v[vgprValuC+29] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+30], v[vgprValuC+31] // sba=1 tt0=0[2:3] -> bf16

/* reuse hoisted dwordx4 base in v182 (addrDVgpr=165, N=4) */

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N4_end:  /// end of N group blockIdxN=4 (M cbranch target)
v_accvgpr_read_b32 v[vgprValuC+32], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+33], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+34], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+35], acc43          // copy acc to vreg[43]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+32:vgprValuC+32+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+34:vgprValuC+34+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[200:201], v[170:171]
v_mov_b64 v[202:203], v[172:173]
v_accvgpr_read_b32 v[vgprValuC+36], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+37], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+38], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+39], acc47          // copy acc to vreg[47]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+36:vgprValuC+36+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+38:vgprValuC+38+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[204:205], v[170:171]
v_mov_b64 v[206:207], v[172:173]
s_mul_i32 s80, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s80        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v176, v[vgprValuC+32], v[vgprValuC+33] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+34], v[vgprValuC+35] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v178, v[vgprValuC+36], v[vgprValuC+37] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+38], v[vgprValuC+39] // sba=1 tt0=0[2:3] -> bf16

/* reuse hoisted dwordx4 base in v182 (addrDVgpr=165, N=5) */

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N5_end:  /// end of N group blockIdxN=5 (M cbranch target)
label_subtile_all_stores_end_1:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End                              // jump to end
label_GW_End:
.set sgprSrdD, UNDEF
.set sgprSrdBias, UNDEF
.set sgprActivationType, UNDEF
.set sgpractivationBeta, UNDEF
.set sgpractivationAlpha, UNDEF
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
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[60:67], acc[0:3], v26, v158 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:16384            // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:16384            // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v10 offset:18432            // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:18432            // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[124:127], v15 offset:16384          // SubtileB[2, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[68:75], acc[8:11], v26, v158 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[128:131], v17 offset:16384          // SubtileB[2, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[76:83], acc[16:19], v26, v159 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[132:135], v15 offset:18432          // SubtileB[3, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[84:91], acc[24:27], v26, v159 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
ds_read_b128 v[136:139], v17 offset:18432          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[92:99], acc[32:35], v26, v160 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=0] * B[4,K=0]
ds_read_b128 v[140:143], v15 offset:20480          // SubtileB[4, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[100:107], acc[40:43], v26, v160 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=0] * B[5,K=0]
ds_read_b128 v[144:147], v17 offset:20480          // SubtileB[4, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[60:67], acc[4:7], v26, v158 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
ds_read_b128 v[148:151], v15 offset:22528          // SubtileB[5, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[68:75], acc[12:15], v26, v158 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[152:155], v17 offset:22528          // SubtileB[5, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[76:83], acc[20:23], v26, v159 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=0] * B[2,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[84:91], acc[28:31], v26, v159 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=0] * B[3,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[92:99], acc[36:39], v26, v160 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=0] * B[4,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[100:107], acc[44:47], v26, v160 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=0] * B[5,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[44:51], v[108:115], acc[0:3], v26, v158 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[44:51], v[116:123], acc[8:11], v26, v158 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[44:51], v[124:131], acc[16:19], v26, v159 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[44:51], v[132:139], acc[24:27], v26, v159 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[44:51], v[140:147], acc[32:35], v26, v160 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=1] * B[4,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[44:51], v[148:155], acc[40:43], v26, v160 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=1] * B[5,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[52:59], v[108:115], acc[4:7], v26, v158 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[52:59], v[116:123], acc[12:15], v26, v158 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[52:59], v[124:131], acc[20:23], v26, v159 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=1] * B[2,K=1]
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[52:59], v[132:139], acc[28:31], v26, v159 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=1] * B[3,K=1]
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v20, v20, v21
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[52:59], v[140:147], acc[36:39], v26, v160 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=1] * B[4,K=1]
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v23, v23, v24
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[52:59], v[148:155], acc[44:47], v26, v160 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=1] * B[5,K=1]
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
s_cbranch_scc1 label_NoBranch_20                   // Only branch on scc0
// not eligible -> not fused (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_NGLL_C0_PlainNGLL, 4          // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_NGLL_C0_PlainNGLL
label_NoBranch_20:
/* NGLL_C0_PostLoopInitInNGLL */
/* NGLL_C0_INIT start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[60:67], acc[0:3], v26, v158 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
/* computeStoreVgprs */
v_lshrrev_b32 v165, 6, v[vgprSerial]               // 165 = Serial / 64
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:16384            // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:16384            // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v10 offset:18432            // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:18432            // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[124:127], v15 offset:16384          // SubtileB[2, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[68:75], acc[8:11], v26, v158 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
v_lshrrev_b32 v166, 2, v165                        // 166 = 165 / 4
s_mov_b32 s38, 96                                  // wave coordination offset 1
s_add_u32 s[sgprSrdA], s[sgprSrdA], 4096            // A: advance SRD by 256 bytes
ds_read_b128 v[128:131], v17 offset:16384          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[76:83], acc[16:19], v26, v159 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
v_mul_lo_u32 v162, s38, v166                       // wave coordination offset 1
v_and_b32 v166, 15, v[vgprSerial]                  // v166 = v[vgprSerial] % 16
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[132:135], v15 offset:18432          // SubtileB[3, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[84:91], acc[24:27], v26, v159 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
v_add_lshl_u32 v162, v166, v162, 0                 // coordination 1 = vwB *(wave_id1 + tid1)
v_mul_lo_u32 v163, v162, s[sgprStrideC1J]          //  offset 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
ds_read_b128 v[136:139], v17 offset:18432          // SubtileB[3, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[92:99], acc[32:35], v26, v160 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=0] * B[4,K=0]
v_mul_lo_u32 v164, v162, s[sgprStrideD1J]          //  offset 1
v_and_b32 v166, 3, v165                            // v166 = v165 % 4
/* Emit code to swap B GR m0 offsets */
ds_read_b128 v[140:143], v15 offset:20480          // SubtileB[4, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[100:107], acc[40:43], v26, v160 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=0] * B[5,K=0]
v_lshlrev_b32 v166, 5, v166                        // wave coordination offset 0
v_and_b32 v161, 63, v[vgprSerial]                  // v161 = v[vgprSerial] % 64
/* Scale SRD update: MXSA += 256 */
ds_read_b128 v[144:147], v17 offset:20480          // SubtileB[4, 1] subIterK=0 read=1
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 256      // MXSA: advance SRD by 256 bytes
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[60:67], acc[4:7], v26, v158 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
v_lshrrev_b32 v161, 4, v161                        // 161 = 161 / 16
v_lshlrev_b32 v161, 2, v161                        // thread0 * continuous_output
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
ds_read_b128 v[148:151], v15 offset:22528          // SubtileB[5, 1] subIterK=0 read=0
/* Emit code to swap MXSA GR m0 offsets */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[68:75], acc[12:15], v26, v158 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
v_add_lshl_u32 v161, v166, v161, 0                 // coordination 0 = vwA *(wave_id0 + tid0)
s_mul_i32 s38, 128, s[sgprWorkGroup0]              // wgp0 * MT0
ds_read_b128 v[152:155], v17 offset:22528          // SubtileB[5, 1] subIterK=0 read=1
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[76:83], acc[20:23], v26, v159 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=0] * B[2,K=0]
v_add_u32 v161, s38, v161                          // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
s_mul_i32 s38, 96, s[sgprWorkGroup1]               // wgp1 * MT1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[84:91], acc[28:31], v26, v159 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=0] * B[3,K=0]
v_add_u32 v162, s38, v162                          // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[92:99], acc[36:39], v26, v160 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=0] * B[4,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[100:107], acc[44:47], v26, v160 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=0] * B[5,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[44:51], v[108:115], acc[0:3], v26, v158 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v20, v20, v21
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v23, v23, v24
ds_read_b128 v[28:31], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v10 offset:2048             // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v12 offset:2048             // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[4, 0] subIterK=0 read=0
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[44:51], v[116:123], acc[8:11], v26, v158 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[4, 0] subIterK=0 read=1
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[44:51], v[124:131], acc[16:19], v26, v159 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[5, 0] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[44:51], v[132:139], acc[24:27], v26, v159 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
s_barrier                                          // Barrier
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[5, 0] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[44:51], v[140:147], acc[32:35], v26, v160 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=1] * B[4,K=1]
ds_read_b32 v25, v20 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[44:51], v[148:155], acc[40:43], v26, v160 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=1] * B[5,K=1]
ds_read_b32 v27, v23 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[52:59], v[108:115], acc[4:7], v26, v158 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
ds_read_b32 v156, v23 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[52:59], v[116:123], acc[12:15], v26, v158 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
ds_read_b32 v157, v23 offset:512                   // scaleMXSB[group2,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[52:59], v[124:131], acc[20:23], v26, v159 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=1] * B[2,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[52:59], v[132:139], acc[28:31], v26, v159 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=1] * B[3,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[52:59], v[140:147], acc[36:39], v26, v160 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=1] * B[4,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[52:59], v[148:155], acc[44:47], v26, v160 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=1] * B[5,K=1]
/* NGLL_C0_INIT end */
s_branch label_NGLL_C0_PostInitNGLL                // PostLoopStoreInNll: PostLoopInitInNGLL done, skip plainNGLL
label_NGLL_C0_PlainNGLL:
/* NGLL_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[60:67], acc[0:3], v26, v158 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:16384            // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:16384            // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v10 offset:18432            // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:18432            // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[124:127], v15 offset:16384          // SubtileB[2, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[68:75], acc[8:11], v26, v158 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_add_u32 s[sgprSrdA], s[sgprSrdA], 4096            // A: advance SRD by 256 bytes
ds_read_b128 v[128:131], v17 offset:16384          // SubtileB[2, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[76:83], acc[16:19], v26, v159 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
/* Emit code to swap A GR m0 offsets */
ds_read_b128 v[132:135], v15 offset:18432          // SubtileB[3, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[84:91], acc[24:27], v26, v159 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 256            // B: advance SRD by 256 bytes
ds_read_b128 v[136:139], v17 offset:18432          // SubtileB[3, 1] subIterK=0 read=1
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[92:99], acc[32:35], v26, v160 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=0] * B[4,K=0]
/* Emit code to swap B GR m0 offsets */
ds_read_b128 v[140:143], v15 offset:20480          // SubtileB[4, 1] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[100:107], acc[40:43], v26, v160 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=0] * B[5,K=0]
/* Scale SRD update: MXSA += 256 */
ds_read_b128 v[144:147], v17 offset:20480          // SubtileB[4, 1] subIterK=0 read=1
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 256      // MXSA: advance SRD by 256 bytes
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[60:67], acc[4:7], v26, v158 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
ds_read_b128 v[148:151], v15 offset:22528          // SubtileB[5, 1] subIterK=0 read=0
/* Emit code to swap MXSA GR m0 offsets */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[68:75], acc[12:15], v26, v158 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[152:155], v17 offset:22528          // SubtileB[5, 1] subIterK=0 read=1
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[76:83], acc[20:23], v26, v159 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=0] * B[2,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[84:91], acc[28:31], v26, v159 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=0] * B[3,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[92:99], acc[36:39], v26, v160 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=0] * B[4,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[100:107], acc[44:47], v26, v160 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=0] * B[5,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[44:51], v[108:115], acc[0:3], v26, v158 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v20, v20, v21
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v23, v23, v24
ds_read_b128 v[28:31], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v10 offset:2048             // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v12 offset:2048             // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
ds_read_b128 v[92:95], v15 offset:8192             // SubtileB[4, 0] subIterK=0 read=0
/* Scale SRD update: MXSB += 256 */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[44:51], v[116:123], acc[8:11], v26, v158 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 256      // MXSB: advance SRD by 256 bytes
ds_read_b128 v[96:99], v17 offset:8192             // SubtileB[4, 0] subIterK=0 read=1
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[44:51], v[124:131], acc[16:19], v26, v159 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
/* Emit code to swap MXSB GR m0 offsets */
ds_read_b128 v[100:103], v15 offset:10240          // SubtileB[5, 0] subIterK=0 read=0
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[44:51], v[132:139], acc[24:27], v26, v159 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
s_barrier                                          // Barrier
ds_read_b128 v[104:107], v17 offset:10240          // SubtileB[5, 0] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[44:51], v[140:147], acc[32:35], v26, v160 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=1] * B[4,K=1]
ds_read_b32 v25, v20 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[44:51], v[148:155], acc[40:43], v26, v160 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=1] * B[5,K=1]
ds_read_b32 v27, v23 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[52:59], v[108:115], acc[4:7], v26, v158 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
ds_read_b32 v156, v23 offset:256                   // scaleMXSB[group1,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[52:59], v[116:123], acc[12:15], v26, v158 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
ds_read_b32 v157, v23 offset:512                   // scaleMXSB[group2,K=0]: load 4B from LDS
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[52:59], v[124:131], acc[20:23], v26, v159 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=1] * B[2,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[52:59], v[132:139], acc[28:31], v26, v159 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=1] * B[3,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[52:59], v[140:147], acc[36:39], v26, v160 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=1] * B[4,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[52:59], v[148:155], acc[44:47], v26, v160 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=1] * B[5,K=1]
/* NGLL_C0 end */
label_NGLL_C0_PostInitNGLL:
label_SkipToNLL:
/* NLL_C0 */

/* PostLoopStoreInNll front guard: FUSED iff (no tail) && beta==0 && full-tile, else PLAIN */

/* Fused-store guard: FULL eligibility hoisted (no-tail && beta==0 && full-tile(M,N) && SK-owner && alpha==1 && SAV==null) -> PostLoopFusedStore, else -> label_NLL_C0_PlainNLL */
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 1          // fused guard: hoisted full eligibility == 1?
s_cbranch_scc1 label_NoBranch_22                   // Only branch on scc0
// not eligible -> not fused (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_NLL_C0_PlainNLL, 4            // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_NLL_C0_PlainNLL
label_NoBranch_22:
/* NLL_C0_FUSED start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[60:67], acc[0:3], v25, v27 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
.set sgprSrdD, 72
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:16384            // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:16384            // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v10 offset:18432            // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:18432            // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[124:127], v15 offset:16384          // SubtileB[2, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[68:75], acc[8:11], v25, v27 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_nop 1                                            // alpha >= numSgprPreload, wait for kern args before
ds_read_b128 v[128:131], v17 offset:16384          // SubtileB[2, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[76:83], acc[16:19], v25, v156 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
ds_read_b128 v[132:135], v15 offset:18432          // SubtileB[3, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[84:91], acc[24:27], v25, v156 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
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
ds_read_b128 v[136:139], v17 offset:18432          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[92:99], acc[32:35], v25, v157 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=0] * B[4,K=0]
s_mov_b32 s[sgprSrdD+2], BufferOOB
ds_read_b128 v[140:143], v15 offset:20480          // SubtileB[4, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[100:107], acc[40:43], v25, v157 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=0] * B[5,K=0]
s_mov_b32 s[sgprSrdD+3], Srd127_96                 // Set bits 127_96 in post-loop SRD
ds_read_b128 v[144:147], v17 offset:20480          // SubtileB[4, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[60:67], acc[4:7], v25, v27 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]

ds_read_b128 v[148:151], v15 offset:22528          // SubtileB[5, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[68:75], acc[12:15], v25, v27 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]

ds_read_b128 v[152:155], v17 offset:22528          // SubtileB[5, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[76:83], acc[20:23], v25, v156 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=0] * B[2,K=0]
s_mul_i32 s78, MT1, s[sgprWorkGroup1]              // <- wg1*MT1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[84:91], acc[28:31], v25, v156 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=0] * B[3,K=0]
s_mul_hi_u32 s77, s78, s[sgprStrideD1J]            // ScaleD s78 by Stride
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[92:99], acc[36:39], v25, v157 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=0] * B[4,K=0]
s_mul_i32 s76, s78, s[sgprStrideD1J]               // ScaleD s78 by Stride
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[100:107], acc[44:47], v25, v157 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=0] * B[5,K=0]
s_lshl_b64 s[76:77], s[76:77], 1                   // scale by bpe
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[44:51], v[108:115], acc[0:3], v25, v27 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s76        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s77       // add hi to SRD
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[44:51], v[116:123], acc[8:11], v25, v27 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]

/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v20, v20, v21
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[52:59], v[108:115], acc[4:7], v25, v27 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v23, v23, v24
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[52:59], v[116:123], acc[12:15], v25, v27 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
/* NLL_C0_FUSED end */
/* PostLoopStoreInNll 4d-3a: beta0/NonEdge D store inside FUSED NLL */
.set vgprValuC, 168
.set sgprAddressScaleA, 40
.set sgprAddressScaleB, 42
.set sgprAddressScaleAlphaVec, 56
.set sgprAddressBias, 60
.set sgprBiasType, 62
.set sgprBiasStride, 63
.set sgpractivationAlpha, 64
.set sgpractivationBeta, 65
.set sgprActivationType, 66
/* Check if custom structure pointer is null */
s_and_b32 s38, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s38, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalEpilogueStruct_1  // branch if ArgType == 2
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 160 // 160
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 176 // 176
s_load_dwordx4 s[60:63], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_load_dwordx2 s[64:65], s[sgprKernArgAddress:sgprKernArgAddress+1], 200 // 200
s_load_dword s66, s[sgprKernArgAddress:sgprKernArgAddress+1], 208 // 208
s_branch label_LoadExternalEpilogueStructEnd_1
label_LoadExternalEpilogueStruct_1:
s_load_dwordx4 s[40:43], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 216 // 216
s_load_dwordx4 s[60:63], s[sgprKernArgAddress:sgprKernArgAddress+1], 224 // 224
s_load_dwordx2 s[64:65], s[sgprKernArgAddress:sgprKernArgAddress+1], 256 // 256
s_load_dword s66, s[sgprKernArgAddress:sgprKernArgAddress+1], 264 // 264
label_LoadExternalEpilogueStructEnd_1:
s_cmp_eq_u32 s38, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadDFused2
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GeneralBatchedGemmLoadDFused2
label_StridedBatchedGemmLoadDFused2:  /// Computing the Batch Matrix's base address for Strided Batched GEMM
s_mul_hi_u32 s77, s[sgprWorkGroup2], s[sgprStrideDK] // ScaleD s[sgprWorkGroup2] by Stride
s_mul_i32 s76, s[sgprWorkGroup2], s[sgprStrideDK]  // ScaleD s[sgprWorkGroup2] by Stride
s_lshl_b64 s[76:77], s[76:77], 1                   // scale by bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s76        // add lo to SRD
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s77       // add hi to SRD
s_branch label_GeneralBatchedGemmLoadDFused2_End
label_GeneralBatchedGemmLoadDFused2:  /// Computing the Batch Matrix's base address for General Batched GEMM
s_mul_i32 s76, 8, s[sgprWorkGroup2]                // Compute stride in bytes into Pointer Array
s_add_u32 s76, s76, s[sgprAddressD+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s77, s[sgprAddressD+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[76:77], s[76:77], 0               // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for the Matrix Address Load from the Pointer Array
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s76        // Offsetting within the Batch Matrix [Lower half of address]
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s77       // Offsetting within the Batch Matrix [Higher half of address]
s_load_dwordx2 s[76:77], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xd4 // Load batchOffsetD from kernel args
s_waitcnt lgkmcnt(0)                               // Wait for Matrix Address and Batch Offset Loads
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s76        // Add matrix address to SRD (low)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], s77       // Add matrix address to SRD (high)
label_GeneralBatchedGemmLoadDFused2_End:  /// End of label GeneralBatchedGemmLoadDFused2

.set sgprSrdBias, 76
s_waitcnt 0                                        // PostLoopStoreInNll: drain NLL DS/global traffic before fused store
/* PostLoopStoreInNll init-hoist: reuse coord0/1/coutRowPtrD from PostLoopInitInNGLL */

/* PLSIN numIter<PGR: refill hoisted store coords when NGLL was skipped */
s_lshr_b32 s38, s[sgprSizesSum+0], 0x8             // numIter = SizesSum / DepthU
s_cmp_ge_u32 s38, 2                                // numIter >= PGR? (NGLL ran -> hoisted coords valid)
s_cbranch_scc1 label_PLSIN_coordsValid_1           // coords already computed by NGLL init-hoist -> skip recompute
/* computeStoreVgprs */
v_lshrrev_b32 v165, 6, v[vgprSerial]               // 165 = Serial / 64
v_lshrrev_b32 v166, 2, v165                        // 166 = 165 / 4
s_mov_b32 s38, 96                                  // wave coordination offset 1
v_mul_lo_u32 v162, s38, v166                       // wave coordination offset 1
v_and_b32 v166, 15, v[vgprSerial]                  // v166 = v[vgprSerial] % 16
v_add_lshl_u32 v162, v166, v162, 0                 // coordination 1 = vwB *(wave_id1 + tid1)
v_mul_lo_u32 v163, v162, s[sgprStrideC1J]          //  offset 1
v_mul_lo_u32 v164, v162, s[sgprStrideD1J]          //  offset 1
v_and_b32 v166, 3, v165                            // v166 = v165 % 4
v_lshlrev_b32 v166, 5, v166                        // wave coordination offset 0
v_and_b32 v161, 63, v[vgprSerial]                  // v161 = v[vgprSerial] % 64
v_lshrrev_b32 v161, 4, v161                        // 161 = 161 / 16
v_lshlrev_b32 v161, 2, v161                        // thread0 * continuous_output
v_add_lshl_u32 v161, v166, v161, 0                 // coordination 0 = vwA *(wave_id0 + tid0)
s_mul_i32 s38, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_add_u32 v161, s38, v161                          // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
s_mul_i32 s38, 96, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v162, s38, v162                          // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1
label_PLSIN_coordsValid_1:

/******************************************/
/* Global Write Elements                  */
/******************************************/
s_waitcnt lgkmcnt(0)                               // wait for 52 bytes of kern args.
s_add_u32 s38, s[sgprWorkGroup2], 0x1
s_mul_i32 s38, s[sgprBiasStride], s38              // stride * (wg+1)
s_cmp_eq_u32 s38, 0                                // bias stride = 0?
s_cselect_b32 s38, s[sgprSizeI], s38
s_mov_b64 s[sgprSrdBias+0:sgprSrdBias+0+1], s[sgprAddressBias+0:sgprAddressBias+0+1] // init SRD base address
s_mov_b32 s[sgprSrdBias+3], Srd127_96              // Set bits 127_96 in post-loop SRD
s_cmp_eq_u64 s[sgprAddressBias+0:sgprAddressBias+0+1], 0 // AddressBias == 0 (null) ?
s_cselect_b32 s[sgprSrdBias+2], 0, s38             // num_records = (Address == 0) ? 0 : len

label_Load_Biasf32_0_1:
s_cmpk_lg_u32 s[sgprBiasType], 0                   // BiasType != 0
s_cbranch_scc1 label_Load_Biasbf16_0_1             // Branch if true

/******************************************/
/* Read vector to LDS                     */
/******************************************/
s_mul_i32 s38, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_add_u32 v165, s38, v[vgprSerial]                 // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x4, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s38, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v167, s38, v165                          // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v167, 0x2, v167                      // Global bias address scaled by BPE
s_mul_i32 s38, 96, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v165, s38, v[vgprSerial]                 // coord 1 = wgp1 * MT1 + thread offset
buffer_load_dword v166, v167, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0 // Load Bias
v_lshlrev_b32 v165, 0x2, v[vgprSerial]             // Local address scaled by BPE
s_barrier                                          // wait for all global loads.
s_waitcnt vmcnt(0)                                 // wait for global load
ds_write_b32 v165, v166 offset:0                   // store bias
s_branch label_Load_Bias_End_1                     // Branch to load bias end
label_Load_Biasbf16_0_1:
s_cmpk_lg_u32 s[sgprBiasType], 7                   // BiasType != 7
s_cbranch_scc1 label_Load_Bias_End_1               // Branch if true

/******************************************/
/* Read vector to LDS                     */
/******************************************/
s_mul_i32 s38, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_add_u32 v165, s38, v[vgprSerial]                 // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x2, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s38, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v167, s38, v165                          // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v167, 0x1, v167                      // Global bias address scaled by BPE
s_mul_i32 s38, 96, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v165, s38, v[vgprSerial]                 // coord 1 = wgp1 * MT1 + thread offset
buffer_load_short_d16 v166, v167, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0 // Load Bias
v_lshlrev_b32 v165, 0x2, v[vgprSerial]             // Local address scaled by BPE
s_barrier                                          // wait for all global loads.
s_waitcnt vmcnt(0)                                 // wait for global load
v_cvt_f32_bf16 v166, v166 src0_sel:WORD_0          // cvt bf16 to fp32. 
ds_write_b32 v165, v166 offset:0                   // store bias
s_branch label_Load_Bias_End_1                     // Branch to load bias end
label_Load_Bias_End_1:

/* hoisted 16bit dwordx4 store lane math (wave-invariant, once per store) */
v_and_b32 v181, 63, v[vgprSerial]                  // lane_id = Serial & (WS-1)
v_lshrrev_b32 v181, 4, v181                        // lane_group = lane_id >> 4
v_lshlrev_b32 v181, 3, v181                        // vgprLaneGroupDelta = lane_group * 8
v_lshrrev_b32 v180, 3, v181                        // lane_group = vgprLaneGroupDelta >> 3
v_and_b32 v180, 1, v180                            // lane_group & 1
v_mul_lo_u32 v180, v180, 24                        // (lane_group&1)*12 rows = permlane16 row-byte delta
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_To_Activation_Gelu_VW4_1      // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_To_Activation_Relu_VW4_1      // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_To_Activation_Sigmoid_VW4_1   // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_To_Activation_Silu_VW4_1      // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_To_Activation_Clamp_VW4_1     // Branch if true
label_To_Activation_None_VW4_1:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_None_VW4_1, 4      // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd_1
label_To_Activation_Gelu_VW4_1:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_Gelu_VW4_1, 4      // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd_1
label_To_Activation_Relu_VW4_1:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_Relu_VW4_1, 4      // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd_1
label_To_Activation_Sigmoid_VW4_1:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_Sigmoid_VW4_1, 4   // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd_1
label_To_Activation_Silu_VW4_1:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_Silu_VW4_1, 4      // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd_1
label_To_Activation_Clamp_VW4_1:
s_getpc_b64 s[38:39]                               // addr of next instr
s_add_i32 s67, label_Activation_Clamp_VW4_1, 4     // target branch offset
s_add_u32 s38, s38, s67                            // add target branch offset
s_addc_u32 s39, s39, 0                             // add high and carry
s_branch label_ActivationSetPCAddrEnd_1
label_ActivationSetPCAddrEnd_1:
label_GW_B0_GSU1_1:
label_GW_B0_FD0_GSU1_1:
label_GW_B0_FD0_VW4_GSU1_Then_1:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=6 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (2,0,0,0:vw4); (2,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s80, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v167, v161, s80
v_lshlrev_b32 v167, 0x2, v167                      // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[208:211], v167 offset:0             // load Bias
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
ds_read_b128 v[216:219], v167 offset:64            // load Bias
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
/* (d1,vc1,d0,vc0)=(2,0,1,0) */
v_add_lshl_u32 v165, v164, v161, 1                 // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=161, coord0Vgpr=161 (multiple bpe)

/* apply mask, calc new C and issue writes */

/* permlane16 row-byte delta already hoisted out of the batch preamble */

/* 16bit dwordx4: lane_group*8 already hoisted out of the batch preamble */

s_waitcnt lgkmcnt(1)                               // dscnt(1) = 2 - 1 (bias) (interleaved)
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+18:vgprValuC+18+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[184:185], v[170:171]
v_mov_b64 v[186:187], v[172:173]

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 2 (bias) (interleaved)
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+22:vgprValuC+22+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[188:189], v[170:171]
v_mov_b64 v[190:191], v[172:173]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[44:51], v[124:131], acc[16:19], v25, v156 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
v_cvt_pk_bf16_f32 v176, v[vgprValuC+16], v[vgprValuC+17] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+18], v[vgprValuC+19] // sba=0 tt0=0[2:3] -> bf16
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[52:59], v[124:131], acc[20:23], v25, v156 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=1] * B[2,K=1]
v_cvt_pk_bf16_f32 v178, v[vgprValuC+20], v[vgprValuC+21] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+22], v[vgprValuC+23] // sba=1 tt0=0[2:3] -> bf16

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_add_u32 v182, v165, v180                         // adjusted D addr = addrDVgpr + (lane_group&1)*12rows

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N0_end_1:  /// end of N group blockIdxN=0 (M cbranch target)
v_accvgpr_read_b32 v[vgprValuC+24], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+25], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+26], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+27], acc11          // copy acc to vreg[11]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+26:vgprValuC+26+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[192:193], v[170:171]
v_mov_b64 v[194:195], v[172:173]
v_accvgpr_read_b32 v[vgprValuC+28], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+29], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+30], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+31], acc15          // copy acc to vreg[15]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+30:vgprValuC+30+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[196:197], v[170:171]
v_mov_b64 v[198:199], v[172:173]
s_mul_i32 s80, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s80        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[44:51], v[132:139], acc[24:27], v25, v156 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
v_cvt_pk_bf16_f32 v176, v[vgprValuC+24], v[vgprValuC+25] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+26], v[vgprValuC+27] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v178, v[vgprValuC+28], v[vgprValuC+29] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+30], v[vgprValuC+31] // sba=1 tt0=0[2:3] -> bf16

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */

/* reuse hoisted dwordx4 base in v182 (addrDVgpr=165, N=1) */

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N1_end_1:  /// end of N group blockIdxN=1 (M cbranch target)
v_accvgpr_read_b32 v[vgprValuC+32], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+33], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+34], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+35], acc19          // copy acc to vreg[19]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+32:vgprValuC+32+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+34:vgprValuC+34+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[200:201], v[170:171]
v_mov_b64 v[202:203], v[172:173]
v_accvgpr_read_b32 v[vgprValuC+36], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+37], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+38], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+39], acc23          // copy acc to vreg[23]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+36:vgprValuC+36+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+38:vgprValuC+38+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[204:205], v[170:171]
v_mov_b64 v[206:207], v[172:173]
s_mul_i32 s80, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s80        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[44:51], v[140:147], acc[32:35], v25, v157 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=1] * B[4,K=1]
v_cvt_pk_bf16_f32 v176, v[vgprValuC+32], v[vgprValuC+33] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+34], v[vgprValuC+35] // sba=0 tt0=0[2:3] -> bf16
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[52:59], v[132:139], acc[28:31], v25, v156 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=1] * B[3,K=1]
v_cvt_pk_bf16_f32 v178, v[vgprValuC+36], v[vgprValuC+37] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+38], v[vgprValuC+39] // sba=1 tt0=0[2:3] -> bf16
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[52:59], v[140:147], acc[36:39], v25, v157 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=1] * B[4,K=1]

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */

/* reuse hoisted dwordx4 base in v182 (addrDVgpr=165, N=2) */

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N2_end_1:  /// end of N group blockIdxN=2 (M cbranch target)
label_subtile_all_stores_end_2:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #1 (d1,d0,vc1,vc0) = */
/*    (3,0,0,0:vw4); (3,1,0,0:vw4); (4,0,0,0:vw4); (4,1,0,0:vw4); (5,0,0,0:vw4); (5,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
ds_read_b128 v[208:211], v167 offset:0             // load Bias
/* (d1,vc1,d0,vc0)=(3,0,1,0) */
ds_read_b128 v[216:219], v167 offset:64            // load Bias
/* (d1,vc1,d0,vc0)=(4,0,0,0) */
/* (d1,vc1,d0,vc0)=(4,0,1,0) */
/* (d1,vc1,d0,vc0)=(5,0,0,0) */
/* (d1,vc1,d0,vc0)=(5,0,1,0) */

/* apply mask, calc new C and issue writes */

/* permlane16 row-byte delta already hoisted out of the batch preamble */

/* 16bit dwordx4: lane_group*8 already hoisted out of the batch preamble */

s_waitcnt lgkmcnt(1)                               // dscnt(1) = 2 - 1 (bias) (interleaved)
v_accvgpr_read_b32 v[vgprValuC+16], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+17], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+18], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+19], acc27          // copy acc to vreg[27]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+18:vgprValuC+18+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[184:185], v[170:171]
v_mov_b64 v[186:187], v[172:173]

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 2 (bias) (interleaved)
v_accvgpr_read_b32 v[vgprValuC+20], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+21], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+22], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+23], acc31          // copy acc to vreg[31]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+22:vgprValuC+22+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[188:189], v[170:171]
v_mov_b64 v[190:191], v[172:173]
s_mul_i32 s80, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s80        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[44:51], v[148:155], acc[40:43], v25, v157 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=1] * B[5,K=1]
v_cvt_pk_bf16_f32 v176, v[vgprValuC+16], v[vgprValuC+17] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+18], v[vgprValuC+19] // sba=0 tt0=0[2:3] -> bf16
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[52:59], v[148:155], acc[44:47], v25, v157 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=1] * B[5,K=1]
v_cvt_pk_bf16_f32 v178, v[vgprValuC+20], v[vgprValuC+21] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+22], v[vgprValuC+23] // sba=1 tt0=0[2:3] -> bf16

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */

/* reuse hoisted dwordx4 base in v182 (addrDVgpr=165, N=3) */

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N3_end_1:  /// end of N group blockIdxN=3 (M cbranch target)
v_accvgpr_read_b32 v[vgprValuC+24], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+25], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+26], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+27], acc35          // copy acc to vreg[35]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+26:vgprValuC+26+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[192:193], v[170:171]
v_mov_b64 v[194:195], v[172:173]
v_accvgpr_read_b32 v[vgprValuC+28], acc36          // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+29], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+30], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+31], acc39          // copy acc to vreg[39]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+30:vgprValuC+30+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[196:197], v[170:171]
v_mov_b64 v[198:199], v[172:173]
s_mul_i32 s80, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s80        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v176, v[vgprValuC+24], v[vgprValuC+25] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+26], v[vgprValuC+27] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v178, v[vgprValuC+28], v[vgprValuC+29] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+30], v[vgprValuC+31] // sba=1 tt0=0[2:3] -> bf16

/* reuse hoisted dwordx4 base in v182 (addrDVgpr=165, N=4) */

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N4_end_1:  /// end of N group blockIdxN=4 (M cbranch target)
v_accvgpr_read_b32 v[vgprValuC+32], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+33], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+34], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+35], acc43          // copy acc to vreg[43]
v_pk_add_f32 v[170:171], v[208:209], v[vgprValuC+32:vgprValuC+32+1] // C += bias
v_pk_add_f32 v[172:173], v[210:211], v[vgprValuC+34:vgprValuC+34+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[200:201], v[170:171]
v_mov_b64 v[202:203], v[172:173]
v_accvgpr_read_b32 v[vgprValuC+36], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+37], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+38], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+39], acc47          // copy acc to vreg[47]
v_pk_add_f32 v[170:171], v[216:217], v[vgprValuC+36:vgprValuC+36+1] // C += bias
v_pk_add_f32 v[172:173], v[218:219], v[vgprValuC+38:vgprValuC+38+1] // C += bias
s_swappc_b64 s[58:59], s[38:39]
v_mov_b64 v[204:205], v[170:171]
v_mov_b64 v[206:207], v[172:173]
s_mul_i32 s80, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s80        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v176, v[vgprValuC+32], v[vgprValuC+33] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v177, v[vgprValuC+34], v[vgprValuC+35] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v178, v[vgprValuC+36], v[vgprValuC+37] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v179, v[vgprValuC+38], v[vgprValuC+39] // sba=1 tt0=0[2:3] -> bf16

/* reuse hoisted dwordx4 base in v182 (addrDVgpr=165, N=5) */

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v176, v178                   // swap dwords 0↔2
s_nop 0 // hazscan: valu-permlane
v_permlane16_swap_b32 v177, v179                   // swap dwords 1↔3

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[176:179], v182, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
label_subtile_skip_store_N5_end_1:  /// end of N group blockIdxN=5 (M cbranch target)
label_subtile_all_stores_end_3:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End_1                            // jump to end
label_GW_End_1:
.set sgprSrdD, UNDEF
.set sgprSrdBias, UNDEF
.set sgprActivationType, UNDEF
.set sgpractivationBeta, UNDEF
.set sgpractivationAlpha, UNDEF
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
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[60:67], acc[0:3], v25, v27 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[44:47], v10 offset:16384            // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v12 offset:16384            // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v10 offset:18432            // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v12 offset:18432            // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[108:111], v15 offset:12288          // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[112:115], v17 offset:12288          // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[116:119], v15 offset:14336          // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[120:123], v17 offset:14336          // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[124:127], v15 offset:16384          // SubtileB[2, 1] subIterK=0 read=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[68:75], acc[8:11], v25, v27 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
ds_read_b128 v[128:131], v17 offset:16384          // SubtileB[2, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[76:83], acc[16:19], v25, v156 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
ds_read_b128 v[132:135], v15 offset:18432          // SubtileB[3, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[84:91], acc[24:27], v25, v156 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
ds_read_b128 v[136:139], v17 offset:18432          // SubtileB[3, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[92:99], acc[32:35], v25, v157 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=0] * B[4,K=0]
ds_read_b128 v[140:143], v15 offset:20480          // SubtileB[4, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[100:107], acc[40:43], v25, v157 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=0] * B[5,K=0]
ds_read_b128 v[144:147], v17 offset:20480          // SubtileB[4, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[60:67], acc[4:7], v25, v27 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
ds_read_b128 v[148:151], v15 offset:22528          // SubtileB[5, 1] subIterK=0 read=0
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[68:75], acc[12:15], v25, v27 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
ds_read_b128 v[152:155], v17 offset:22528          // SubtileB[5, 1] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[76:83], acc[20:23], v25, v156 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=0] * B[2,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[84:91], acc[28:31], v25, v156 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=0] * B[3,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[92:99], acc[36:39], v25, v157 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=0] * B[4,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[100:107], acc[44:47], v25, v157 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=0] * B[5,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[44:51], v[108:115], acc[0:3], v25, v27 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[44:51], v[116:123], acc[8:11], v25, v27 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[44:51], v[124:131], acc[16:19], v25, v156 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[44:51], v[132:139], acc[24:27], v25, v156 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[44:51], v[140:147], acc[32:35], v25, v157 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=1] * B[4,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[44:51], v[148:155], acc[40:43], v25, v157 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=1] * B[5,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[52:59], v[108:115], acc[4:7], v25, v27 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
/* Emit code to swap A LR vgpr offsets */
v_xor_b32 v10, v10, v11
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[52:59], v[116:123], acc[12:15], v25, v27 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
v_xor_b32 v12, v12, v13
/* Emit code to swap B LR vgpr offsets */
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[52:59], v[124:131], acc[20:23], v25, v156 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=1] * B[2,K=1]
v_xor_b32 v15, v15, v16
v_xor_b32 v17, v17, v18
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[52:59], v[132:139], acc[28:31], v25, v156 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=1] * B[3,K=1]
/* Emit code to swap MXSA LR vgpr offsets */
v_xor_b32 v20, v20, v21
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[52:59], v[140:147], acc[36:39], v25, v157 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=1] * B[4,K=1]
/* Emit code to swap MXSB LR vgpr offsets */
v_xor_b32 v23, v23, v24
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[52:59], v[148:155], acc[44:47], v25, v157 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=1] * B[5,K=1]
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
v_and_b32 v93, 63, v[vgprSerial]                   // tail_kReg = Serial & 63 (Serial % 64)
v_lshrrev_b32 v93, 4, v93                          // tail_kReg >>= 4 (tail_kReg / 16)
v_lshlrev_b32 v94, 5, v93                          // laneK_0 = tail_kReg << 5 (tail_kReg * 32)
v_sub_i32 v95, s[sgprLoopCounterL], v94            // diff = rem - laneK_0 (shared across all subIterK)
/* TAILLOOP start */
/* partition=0 subIterK=0 */
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 16256
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], 0 offen offset:2048 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 17280
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], 0 offen offset:2048 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2048
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], s13 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3072
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], s13 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 18304
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v8, s[sgprSrdA:sgprSrdA+3], s13 offen offset:2048 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 19328
s_nop 0 // hazscan: m0-ldsdma
s_sub_u32 m0, m0, 1920 // keep generated LDS destination
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v9, s[sgprSrdA:sgprSrdA+3], s13 offen offset:2048 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12160
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 3, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4096
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:0 lds // grBaseId = 1, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 16256
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s14 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8192
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 20352
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v14, s[sgprSrdB:sgprSrdB+3], s15 offen offset:128 lds // grBaseId = 5, i= 0
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v19, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
s_nop 0 // hazscan: m0-ldsdma
buffer_load_dwordx4 v22, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* partition=0 subIterK=1 */
ds_read_b128 v[28:31], v10 offset:0                // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v12 offset:0                // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v10 offset:2048             // SubtileA[1, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v12 offset:2048             // SubtileA[1, 0] subIterK=0 read=1
ds_read_b128 v[44:47], v15 offset:0                // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v17 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[52:55], v15 offset:2048             // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[56:59], v17 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:4096             // SubtileB[2, 0] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:4096             // SubtileB[2, 0] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:6144             // SubtileB[3, 0] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:6144             // SubtileB[3, 0] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:8192             // SubtileB[4, 0] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:8192             // SubtileB[4, 0] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:10240            // SubtileB[5, 0] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:10240            // SubtileB[5, 0] subIterK=0 read=1
ds_read_b32 v25, v20 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v26, v23 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
ds_read_b32 v27, v23 offset:256                    // scaleMXSB[group1,K=0]: load 4B from LDS
ds_read_b32 v92, v23 offset:512                    // scaleMXSB[group2,K=0]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_cmp_lt_i32 s[38:39], v95, 1                      // mask: diff < 1 (laneK_0 >= rem)
s_nop 1 // hazscan: valu-sgpr-valu
v_cndmask_b32 v93, -1, 0, s[38:39]                 // mask = (diff < 1) ? 0 : -1
v_and_b32 v25, v25, v93                            // mask scale vgpr (reuse A/B mask, subIterK=0)
v_and_b32 v26, v26, v93                            // mask scale vgpr (reuse A/B mask, subIterK=0)
v_and_b32 v27, v27, v93                            // mask scale vgpr (reuse A/B mask, subIterK=0)
v_and_b32 v92, v92, v93                            // mask scale vgpr (reuse A/B mask, subIterK=0)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[44:51], acc[0:3], v25, v26 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[52:59], acc[8:11], v25, v26 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[60:67], acc[16:19], v25, v27 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=0] * B[2,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[68:75], acc[24:27], v25, v27 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=0] * B[3,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[76:83], acc[32:35], v25, v92 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=0] * B[4,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[84:91], acc[40:43], v25, v92 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=0] * B[5,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[44:51], acc[4:7], v25, v26 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[52:59], acc[12:15], v25, v26 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=0] * B[1,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[60:67], acc[20:23], v25, v27 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=0] * B[2,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[68:75], acc[28:31], v25, v27 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=0] * B[3,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[76:83], acc[36:39], v25, v92 op_sel:[1,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=0] * B[4,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[84:91], acc[44:47], v25, v92 op_sel:[1,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=0] * B[5,K=0]
s_mov_b32 s38, 0x80                                // stage literal 128 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s38              // LoopCounter LE 128?
s_cbranch_scc0 label_NoBranch_24                   // Only branch on scc1
// early-exit tail after subIterK=0 (no valid K left) (long)
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_SkipTailLoopL, 4              // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_SkipTailLoopL
label_NoBranch_24:
/* partition=0 subIterK=2 */
ds_read_b128 v[28:31], v10 offset:16384            // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[32:35], v12 offset:16384            // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[36:39], v10 offset:18432            // SubtileA[1, 1] subIterK=0 read=0
ds_read_b128 v[40:43], v12 offset:18432            // SubtileA[1, 1] subIterK=0 read=1
ds_read_b128 v[44:47], v15 offset:12288            // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[48:51], v17 offset:12288            // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v15 offset:14336            // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v17 offset:14336            // SubtileB[1, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v15 offset:16384            // SubtileB[2, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v17 offset:16384            // SubtileB[2, 1] subIterK=0 read=1
ds_read_b128 v[68:71], v15 offset:18432            // SubtileB[3, 1] subIterK=0 read=0
ds_read_b128 v[72:75], v17 offset:18432            // SubtileB[3, 1] subIterK=0 read=1
ds_read_b128 v[76:79], v15 offset:20480            // SubtileB[4, 1] subIterK=0 read=0
ds_read_b128 v[80:83], v17 offset:20480            // SubtileB[4, 1] subIterK=0 read=1
ds_read_b128 v[84:87], v15 offset:22528            // SubtileB[5, 1] subIterK=0 read=0
ds_read_b128 v[88:91], v17 offset:22528            // SubtileB[5, 1] subIterK=0 read=1
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_mov_b32 s56, 0x81                                // stage literal 129 (non-inline)
v_cmp_lt_i32 s[38:39], v95, s56                    // mask: diff < 129 (laneK_1 >= rem)
s_nop 1 // hazscan: valu-sgpr-valu
v_cndmask_b32 v93, -1, 0, s[38:39]                 // mask = (diff < 129) ? 0 : -1
v_and_b32 v25, v25, v93                            // mask scale vgpr (reuse A/B mask, subIterK=1)
v_and_b32 v26, v26, v93                            // mask scale vgpr (reuse A/B mask, subIterK=1)
v_and_b32 v27, v27, v93                            // mask scale vgpr (reuse A/B mask, subIterK=1)
v_and_b32 v92, v92, v93                            // mask scale vgpr (reuse A/B mask, subIterK=1)
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[44:51], acc[0:3], v25, v26 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[8:11], v[28:35], v[52:59], acc[8:11], v25, v26 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[16:19], v[28:35], v[60:67], acc[16:19], v25, v27 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,2] += A[0,K=1] * B[2,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[24:27], v[28:35], v[68:75], acc[24:27], v25, v27 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,3] += A[0,K=1] * B[3,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[32:35], v[28:35], v[76:83], acc[32:35], v25, v92 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,4] += A[0,K=1] * B[4,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[40:43], v[28:35], v[84:91], acc[40:43], v25, v92 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,5] += A[0,K=1] * B[5,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[36:43], v[44:51], acc[4:7], v25, v26 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,0] += A[1,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[12:15], v[36:43], v[52:59], acc[12:15], v25, v26 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,1] += A[1,K=1] * B[1,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[20:23], v[36:43], v[60:67], acc[20:23], v25, v27 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,2] += A[1,K=1] * B[2,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[28:31], v[36:43], v[68:75], acc[28:31], v25, v27 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,3] += A[1,K=1] * B[3,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[36:39], v[36:43], v[76:83], acc[36:39], v25, v92 op_sel:[1,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,4] += A[1,K=1] * B[4,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[44:47], v[36:43], v[84:91], acc[44:47], v25, v92 op_sel:[1,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[1,5] += A[1,K=1] * B[5,K=1]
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
/* ValuC range: [8-56),  */
.set vgprValuC, 8
label_Summation_End_26:
.set sgprLoopCounterL, UNDEF
.set sgprOrigLoopCounter, UNDEF
.set sgprSrdA, UNDEF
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
.set sgpractivationAlpha, 82
.set sgpractivationBeta, 83
.set sgprActivationType, 84
s_cmp_eq_u32 s[sgprPostLoopFusedStore], 1          // PostLoopStoreInNll: fused owner already loaded store kernargs?
s_cbranch_scc1 label_SkipStoreSgprLoad             // PostLoopStoreInNll: skip redundant store-kernarg reload for fused owner
/* Check if custom structure pointer is null */
s_and_b32 s8, s[sgprArgType], 0xff                 // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s8, 2                                 // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalEpilogueStruct_2  // branch if ArgType == 2
s_load_dwordx8 s[72:79], s[sgprKernArgAddress:sgprKernArgAddress+1], 160 // 160
s_load_dwordx4 s[80:83], s[sgprKernArgAddress:sgprKernArgAddress+1], 192 // 192
s_load_dword s84, s[sgprKernArgAddress:sgprKernArgAddress+1], 208 // 208
s_branch label_LoadExternalEpilogueStructEnd_2
label_LoadExternalEpilogueStruct_2:
s_load_dwordx4 s[72:75], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_load_dwordx4 s[76:79], s[sgprKernArgAddress:sgprKernArgAddress+1], 216 // 216
s_load_dwordx2 s[80:81], s[sgprKernArgAddress:sgprKernArgAddress+1], 232 // 232
s_load_dwordx2 s[82:83], s[sgprKernArgAddress:sgprKernArgAddress+1], 256 // 256
s_load_dword s84, s[sgprKernArgAddress:sgprKernArgAddress+1], 264 // 264
label_LoadExternalEpilogueStructEnd_2:
label_SkipStoreSgprLoad:
.set sgprSrdC, 60
.set sgprSrdD, 40
.set sgprSrdScaleAlphaVec, 64
.set sgprSrdBias, 88

/* Mapping of Acc register -> C Vgpr register */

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
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xdc // Load batchOffsetC from kernel args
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
s_load_dwordx2 s[56:57], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xd4 // Load batchOffsetD from kernel args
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
v_lshrrev_b32 v13, 6, v[vgprSerial]                // 13 = Serial / 64
v_lshrrev_b32 v14, 2, v13                          // 14 = 13 / 4
s_mov_b32 s8, 96                                   // wave coordination offset 1
v_mul_lo_u32 v10, s8, v14                          // wave coordination offset 1
v_and_b32 v14, 15, v[vgprSerial]                   // v14 = v[vgprSerial] % 16
v_add_lshl_u32 v10, v14, v10, 0                    // coordination 1 = vwB *(wave_id1 + tid1)
v_mul_lo_u32 v11, v10, s[sgprStrideC1J]            //  offset 1
v_mul_lo_u32 v12, v10, s[sgprStrideD1J]            //  offset 1
v_and_b32 v14, 3, v13                              // v14 = v13 % 4
v_lshlrev_b32 v14, 5, v14                          // wave coordination offset 0
v_and_b32 v9, 63, v[vgprSerial]                    // v9 = v[vgprSerial] % 64
v_lshrrev_b32 v9, 4, v9                            // 9 = 9 / 16
v_lshlrev_b32 v9, 2, v9                            // thread0 * continuous_output
v_add_lshl_u32 v9, v14, v9, 0                      // coordination 0 = vwA *(wave_id0 + tid0)
s_mul_i32 s8, 128, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v9, s8, v9                               // coord 0 = (tid0/MI_m)*4 + waveG0*MIB_m + MT0*SG0
s_mul_i32 s8, 96, s[sgprWorkGroup1]                // wgp1 * MT1
v_add_u32 v10, s8, v10                             // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1

/******************************************/
/* Global Write Elements                  */
/******************************************/
s_waitcnt lgkmcnt(0)                               // wait for 52 bytes of kern args.
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GSU                           // Branch to stream-k store code
v_readfirstlane_b32 s8, v6
s_cmp_eq_u32 s8, 1                                 // split == 1 ?
s_cbranch_scc1 label_GSU                           // branch if split == 1
label_GW_B0_2:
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

label_Load_Biasf32_0_2:
s_cmpk_lg_u32 s[sgprBiasType], 0                   // BiasType != 0
s_cbranch_scc1 label_Load_Biasbf16_0_2             // Branch if true

/******************************************/
/* Read vector to LDS                     */
/******************************************/
s_mul_i32 s15, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_add_u32 v13, s15, v[vgprSerial]                  // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x4, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s15, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v16, s15, v13                            // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v16, 0x2, v16                        // Global bias address scaled by BPE
v_lshlrev_b32 v17, 0x2, v13                        // Global scaleAlpha address scaled by BPE
s_mul_i32 s15, 96, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v13, s15, v[vgprSerial]                  // coord 1 = wgp1 * MT1 + thread offset
buffer_load_dword v14, v16, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0 // Load Bias
buffer_load_dword v15, v17, s[sgprSrdScaleAlphaVec:sgprSrdScaleAlphaVec+3], 0 offen offset:0 // Load ScaleAlphaVec
v_lshlrev_b32 v13, 0x2, v[vgprSerial]              // Local address scaled by BPE
s_barrier                                          // wait for all global loads.
s_waitcnt vmcnt(1)                                 // wait for global load
ds_write_b32 v13, v14 offset:0                     // store bias
v_cmp_gt_u32 s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1], s[sgprSrdScaleAlphaVec+2], 0 //  == 0 ?
s_waitcnt vmcnt(0)                                 // wait for global load
s_nop 0 // hazscan: valu-sgpr-valu
v_cndmask_b32 v15, 1.0, v15, s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1] // 1. mul 1 if 0
ds_write_b32 v13, v15 offset:1024                  // store scaleAlpha
s_branch label_Load_Bias_End_2                     // Branch to load bias end
label_Load_Biasbf16_0_2:
s_cmpk_lg_u32 s[sgprBiasType], 7                   // BiasType != 7
s_cbranch_scc1 label_Load_Bias_End_2               // Branch if true

/******************************************/
/* Read vector to LDS                     */
/******************************************/
s_mul_i32 s15, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_add_u32 v13, s15, v[vgprSerial]                  // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x2, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s15, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v16, s15, v13                            // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v16, 0x1, v16                        // Global bias address scaled by BPE
v_lshlrev_b32 v17, 0x2, v13                        // Global scaleAlpha address scaled by BPE
s_mul_i32 s15, 96, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v13, s15, v[vgprSerial]                  // coord 1 = wgp1 * MT1 + thread offset
buffer_load_short_d16 v14, v16, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0 // Load Bias
buffer_load_dword v15, v17, s[sgprSrdScaleAlphaVec:sgprSrdScaleAlphaVec+3], 0 offen offset:0 // Load ScaleAlphaVec
v_lshlrev_b32 v13, 0x2, v[vgprSerial]              // Local address scaled by BPE
s_barrier                                          // wait for all global loads.
s_waitcnt vmcnt(1)                                 // wait for global load
v_cvt_f32_bf16 v14, v14 src0_sel:WORD_0            // cvt bf16 to fp32. 
ds_write_b32 v13, v14 offset:0                     // store bias
v_cmp_gt_u32 s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1], s[sgprSrdScaleAlphaVec+2], 0 //  == 0 ?
s_waitcnt vmcnt(0)                                 // wait for global load
s_nop 0 // hazscan: valu-sgpr-valu
v_cndmask_b32 v15, 1.0, v15, s[sgprAddressScaleAlphaVec:sgprAddressScaleAlphaVec+1] // 1. mul 1 if 0
ds_write_b32 v13, v15 offset:1024                  // store scaleAlpha
s_branch label_Load_Bias_End_2                     // Branch to load bias end
label_Load_Bias_End_2:
.set sgprAddressScaleA, UNDEF
.set sgprAddressScaleB, UNDEF
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprSrdScaleAlphaVec, UNDEF
v_mov_b32 v13, s[sgprAlpha]
s_waitcnt lgkmcnt(0)                               // wait for scaleAB load
v_mul_f32 v13, v13, s8
v_mul_f32 v13, v13, s9
s_nop 0                                            // 1 wait states
s_mov_b32 s15, s[sgprAlpha]                        // Save alpha value
v_readfirstlane_b32 s[sgprAlpha], v13              // Update Alpha

/* hoisted 16bit dwordx4 store lane math (wave-invariant, once per store) */
v_and_b32 v25, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v25, 4, v25                          // lane_group = lane_id >> 4
v_lshlrev_b32 v25, 3, v25                          // vgprLaneGroupDelta = lane_group * 8
v_lshrrev_b32 v24, 3, v25                          // lane_group = vgprLaneGroupDelta >> 3
v_and_b32 v24, 1, v24                              // lane_group & 1
v_mul_lo_u32 v24, v24, 24                          // (lane_group&1)*12 rows = permlane16 row-byte delta
s_cmp_eq_u32 s[sgprStreamKLocalStart], 0           // does wg start tile?
s_cbranch_scc1 label_NoBranch_27                   // Only branch on scc0
s_getpc_b64 s[72:73]                               // addr of next instr
s_add_i32 s74, label_SK_Partials_3, 4              // target branch offset
s_add_u32 s72, s72, s74                            // add target branch offset
s_addc_u32 s73, s73, 0                             // add high and carry
s_setpc_b64 s[72:73]                               // branch to label_SK_Partials_3
label_NoBranch_27:
v_readfirstlane_b32 s72, v1
s_cmp_eq_u32 s[sgprStreamKLocalEnd], s72           // does wg finish tile?
s_cbranch_scc1 label_SK_Store                      // Branch if started and finished tile, go to regular store code
v_readfirstlane_b32 s74, v7
s_add_u32 s73, s74, 1                              // input partial tile index
v_readfirstlane_b32 s75, v2
v_readfirstlane_b32 s76, v3
s_mul_hi_u32 s65, s[sgprPersistentIterationEnd], s75 // s_magic mul, div alg 2
s_lshr_b32 s66, s76, 31                            // tmpS = extract abit
s_mul_i32 s64, s[sgprPersistentIterationEnd], s66  // s_magic mul, div alg 2
s_add_u32 s64, s64, s65
s_and_b32 s66, s76, 2147483647                     // tmpS = remove abit to final shift
s_lshr_b32 s64, s64, s66                           // sMagicDiv Alg 2
s_mul_i32 s64, s64, s72                            // start iteration of partial tile
s_sub_u32 s74, s[sgprPersistentIterationEnd], s64  // calc iterations completed by this WG
label_SK_Fixup:
s_lshl_b32 s64, s73, 2                             // flag offset based on physical partial slot
s_waitcnt vmcnt(0)                                 // acquire: drain before reading partials
v_mov_b32 v19, 0                                   // zero vaddr offset
s_mov_b64 s[92:93], s[sgprAddressFlags:sgprAddressFlags+1]
s_mov_b32 s94, BufferOOB
s_mov_b32 s95, Srd127_96
buffer_load_dword v13, v19, s[92:95], s64 offen offset:0 sc0 sc1 // acquire: get flag (VMEM)
s_waitcnt vmcnt(0)                                 // acquire: wait VMEM flag load
v_readfirstlane_b32 s66, v13                       // move VMEM flag to SGPR for compare
s_cmp_eq_u32 s66, 1                                // check if ready
s_cbranch_scc0 label_SK_Fixup                      // if flag not set, wait and check again
s_waitcnt vmcnt(0)                                 // acquire: drain before reading partials
s_barrier                                          // wait for all workgroups before resetting flag
v_readfirstlane_b32 s66, v[vgprSerial]             // Wave 0 updates flags
s_cmp_eq_u32 s66, 0                                // Check for wave 0
s_cbranch_scc0 label_SK_SkipFlagReset              // Skip flag reset
v_mov_b32 v13, s66                                 // move flag value to vgpr
v_mov_b32 v19, 0                                   // zero vaddr offset
s_mov_b64 s[92:93], s[sgprAddressFlags:sgprAddressFlags+1]
s_mov_b32 s94, BufferOOB
s_mov_b32 s95, Srd127_96
s_sub_u32 s76, 0, exec_lo
s_subb_u32 s77, 0, exec_hi
s_and_saveexec_b64 s[76:77], s[76:77]
buffer_store_dword v13, v19, s[92:95], s64 offen offset:0 sc0 sc1 // reset flag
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
v_readfirstlane_b32 s64, v6
v_readfirstlane_b32 s66, v1
s_mul_i32 s64, s64, s66
v_readfirstlane_b32 s65, v4
v_readfirstlane_b32 s66, v5
s_mul_i32 s65, s65, s66
s_sub_u32 s64, s64, s65                            // skTiles * ItersPerTile - SKItersPerWG * skGrid
v_readfirstlane_b32 s66, v3                        // USO: read MagicShiftItersPerTile from VGPR cache
s_bitcmp1_b32 s66, 29                              // USO on? (bit 29 of MagicShiftItersPerTile); off -> historical global peer size
s_cbranch_scc0 label_SK_PeerGlobal                 // USO off -> historical global mapping
v_readfirstlane_b32 s66, v6
v_readfirstlane_b32 s67, v5
s_cmp_eq_u32 s66, 0                                // skTiles == 0?
s_cbranch_scc1 label_SK_PeerNoTiles                // global peer size
v_cvt_f32_u32 v27, s66                             // skGrid % skTiles
v_rcp_iflag_f32 v27, v27                           // skGrid % skTiles
v_mov_b32 v28, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v27, v28, v27                            // 2^32 / divisor
v_cvt_u32_f32 v27, v27                             // skGrid % skTiles
v_mul_lo_u32 v28, v27, s66                         // refine 2^32 / divisor
v_sub_u32 v28, 0, v28                              // refine 2^32 / divisor
v_mul_hi_u32 v28, v27, v28                         // refine 2^32 / divisor
v_add_u32 v27, v27, v28                            // refine 2^32 / divisor
v_mul_hi_u32 v27, s67, v27                         // skGrid % skTiles
v_mul_lo_u32 v28, v27, s66                         // skGrid % skTiles
v_sub_u32 v28, s67, v28                            // skGrid % skTiles
v_cmpx_ge_u32 exec, v28, s66                       // remainder >= divisor?
v_add_u32 v27, 1, v27                              // quotient + 1
v_sub_u32 v28, v28, s66                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v28, s66                       // remainder >= divisor?
v_add_u32 v27, 1, v27                              // quotient + 1
v_sub_u32 v28, v28, s66                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0 // hazscan: valu-exec-rwlane
v_readfirstlane_b32 s65, v27                       // quotient
v_readfirstlane_b32 s65, v28                       // remainder
s_cmp_eq_u32 s65, 0                                // skGrid % skTiles == 0?
s_cbranch_scc0 label_SK_PeerGlobal                 // ragged -> global peer
label_SK_PeerPerTile:
v_readfirstlane_b32 s66, v6
v_readfirstlane_b32 s67, v5
s_nop 0 // hazscan: valu-sgpr-valu
v_cvt_f32_u32 v27, s66                             // F = skGrid / skTiles
v_rcp_iflag_f32 v27, v27                           // F = skGrid / skTiles
v_mov_b32 v28, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v27, v28, v27                            // 2^32 / divisor
v_cvt_u32_f32 v27, v27                             // F = skGrid / skTiles
v_mul_lo_u32 v28, v27, s66                         // refine 2^32 / divisor
v_sub_u32 v28, 0, v28                              // refine 2^32 / divisor
v_mul_hi_u32 v28, v27, v28                         // refine 2^32 / divisor
v_add_u32 v27, v27, v28                            // refine 2^32 / divisor
v_mul_hi_u32 v27, s67, v27                         // F = skGrid / skTiles
v_mul_lo_u32 v28, v27, s66                         // F = skGrid / skTiles
v_sub_u32 v28, s67, v28                            // F = skGrid / skTiles
v_cmpx_ge_u32 exec, v28, s66                       // remainder >= divisor?
v_add_u32 v27, 1, v27                              // quotient + 1
v_sub_u32 v28, v28, s66                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v28, s66                       // remainder >= divisor?
v_add_u32 v27, 1, v27                              // quotient + 1
v_sub_u32 v28, v28, s66                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0 // hazscan: valu-exec-rwlane
v_readfirstlane_b32 s65, v27                       // quotient
s_mov_b32 s64, s65                                 // F = skGrid / skTiles
v_readfirstlane_b32 s66, v4
v_cvt_f32_u32 v27, s64                             // s = cta % F
v_rcp_iflag_f32 v27, v27                           // s = cta % F
v_mov_b32 v28, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v27, v28, v27                            // 2^32 / divisor
v_cvt_u32_f32 v27, v27                             // s = cta % F
v_mul_lo_u32 v28, v27, s64                         // refine 2^32 / divisor
v_sub_u32 v28, 0, v28                              // refine 2^32 / divisor
v_mul_hi_u32 v28, v27, v28                         // refine 2^32 / divisor
v_add_u32 v27, v27, v28                            // refine 2^32 / divisor
v_mul_hi_u32 v27, s73, v27                         // s = cta % F
v_mul_lo_u32 v28, v27, s64                         // s = cta % F
v_sub_u32 v28, s73, v28                            // s = cta % F
v_cmpx_ge_u32 exec, v28, s64                       // remainder >= divisor?
v_add_u32 v27, 1, v27                              // quotient + 1
v_sub_u32 v28, v28, s64                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v28, s64                       // remainder >= divisor?
v_add_u32 v27, 1, v27                              // quotient + 1
v_sub_u32 v28, v28, s64                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
s_nop 0 // hazscan: valu-exec-rwlane
v_readfirstlane_b32 s65, v27                       // quotient
v_readfirstlane_b32 s65, v28                       // remainder
v_readfirstlane_b32 s67, v1
s_mul_i32 s64, s64, s66                            // F * SKItersPerWG
s_sub_u32 s64, s67, s64                            // remI = ItersPerTile - F*W
s_cmp_lt_u32 s65, s64                              // s < remI?
s_cselect_b32 s65, 1, 0                            // extra iter within tile
s_add_u32 s65, s66, s65                            // chunk = W + (s < remI)
s_branch label_SK_PeerDone                         // skip global peer
label_SK_PeerNoTiles:
label_SK_PeerGlobal:
v_readfirstlane_b32 s66, v4
s_add_u32 s65, s66, 1                              // Add extra iter
s_cmp_lt_u32 s73, s64                              // Check if next WG had an extra iteration
s_cselect_b32 s65, s65, s66                        // Select correct number of iterations for next WG
label_SK_PeerDone:
s_add_u32 s74, s74, s65                            // next partial tile iteration
s_add_u32 s73, s73, 1                              // next partial tile index
v_readfirstlane_b32 s64, v1
s_cmp_lt_u32 s74, s64                              // done loading partial tiles?
s_cbranch_scc1 label_SK_Fixup                      // Branch to continue fixup loop
label_SK_Store:
s_cmpk_eq_u32 s[sgprBeta], 0                       // Beta == 0
s_cbranch_scc0 label_GW_B1_GSU1                    // Branch if Beta is not zero

label_GW_B0_GSU1_2:
label_GW_B0_FD0_GSU1_2:

/* Edge/NonEdge store path check (M): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s64, 127, s[sgprSizeI]                   // s64 = s[sgprSizeI] % 128
s_add_u32 s65, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s65                // wg0 >= nwg0-1 ?
s_cselect_b32 s64, s64, 0                          // myRem = last WG ? rem : 0
s_and_b32 s64, s64, 7                              // myRem % 8 (subtile alignment check)
s_cmpk_gt_u32 s64, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B0_FD0_VW4_GSU1_Else_2     // jump to edge if not subtile-aligned

/* Edge/NonEdge store path check (N (isSize1)): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_mul_hi_u32 s67, s[sgprSizeJ], 89478486           // STATIC_DIV: divisor=96
s_mul_i32 s66, s[sgprSizeJ], 89478486              // tmp = dividend * magic
s_lshr_b64 s[66:67], s[66:67], 33                  // tmp = (dividend * magic) >> shift
s_mov_b32 s65, s66                                 // quotient
s_mul_i32 s66, s65, 96                             // quotient*divisor
s_sub_u32 s64, s[sgprSizeJ], s66                   // rReg = dividend - quotient*divisor
s_add_u32 s65, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s65                // wg1 >= nwg1-1 ?
s_cselect_b32 s64, s64, 0                          // myRem = last WG ? rem : 0
s_and_b32 s64, s64, 0                              // myRem % 1 (subtile alignment check)
s_cmpk_gt_u32 s64, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B0_FD0_VW4_GSU1_Then_2     // jump to edge if not subtile-aligned
label_GW_B0_FD0_VW4_GSU1_NonEdge_2:
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_To_Activation_Gelu_VW4_2_beta_0_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_To_Activation_Relu_VW4_2_beta_0_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_To_Activation_Sigmoid_VW4_2_beta_0_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_To_Activation_Silu_VW4_2_beta_0_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_To_Activation_Clamp_VW4_2_beta_0_1 // Branch if true
label_To_Activation_None_VW4_2_beta_0_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_None_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_7
label_To_Activation_Gelu_VW4_2_beta_0_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Gelu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_7
label_To_Activation_Relu_VW4_2_beta_0_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Relu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_7
label_To_Activation_Sigmoid_VW4_2_beta_0_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Sigmoid_VW4_2, 4   // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_7
label_To_Activation_Silu_VW4_2_beta_0_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Silu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_7
label_To_Activation_Clamp_VW4_2_beta_0_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Clamp_VW4_2, 4     // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_7
label_ActivationSetPCAddrEnd_7:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=12 */

/* UseSubtileImpl NonEdge guards: numValidD1Steps (MatrixInstM=16) and numValid16NBlocks */
v_readfirstlane_b32 s64, v[vgprSerial]             // lane 0 serial of this wave
s_lshr_b32 s64, s64, 6                             // waveId = serial >> 6
s_and_b32 s64, s64, 3                              // waveIdM = waveId & (numWavesM-1=3)
/* M-guard: numValidD1Steps = min(ceil(max(validM-waveBase,0)/16), MIWaveTile[0]=2) */
s_mul_i32 s[sgprSubtileMGuard], s[sgprWorkGroup0], 128 // WG0 * MT0
s_mul_i32 s64, s64, 32                             // waveBase = waveIdM * waveGroupM(32)
s_add_u32 s64, s64, s[sgprSubtileMGuard]           // totalMOffset = waveBase + WG0*MT0
s_sub_u32 s[sgprSubtileMGuard], s[sgprSizeI], s64  // validM_wave = SizeI - totalMOffset; SCC=1 if OOB
s_cselect_b32 s[sgprSubtileMGuard], 0, s[sgprSubtileMGuard] // remainder = 0 if OOB
s_min_u32 s64, s[sgprSubtileMGuard], 32            // validM_wave = min(remainder, waveGroupM=32) (precomputed for exec mask)
s_add_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 15 // ceil: remainder + (16-1)
s_lshr_b32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 4 // numValidD1Steps = ceil(remainder / 16)
s_min_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 2 // clamp to MIWaveTile[0]=2
/* N-guard: numValid16NBlocks = min(max(validN-waveBaseN,0), waveSpanN=96) >> 4 */
s_mul_i32 s[sgprSubtileNGuard], s[sgprWorkGroup1], 96 // WG1 * MT1
s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], s[sgprSubtileNGuard] // validN = SizeJ - WG1*MT1
s_sub_u32 s65, s[sgprSubtileNGuard], 96            // validN_wave - waveSpanN; SCC=1 if validN_wave < waveSpanN
s_cselect_b32 s[sgprSubtileNGuard], s[sgprSubtileNGuard], 96 // min(validN_wave, waveSpanN)
/* SubtileStoreAlign8: SubtileNGuard stores clamped (not >>4) for arbitrary N mask */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (2,0,0,0:vw4); (2,1,0,0:vw4); (3,0,0,0:vw4); (3,1,0,0:vw4); (4,0,0,0:vw4); (4,1,0,0:vw4); (5,0,0,0:vw4); (5,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v27, v9, s72
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[76:79], v27 offset:0                // load Bias
ds_read_b128 v[80:83], v27 offset:1024             // load scaleAlpha
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
ds_read_b128 v[84:87], v27 offset:64               // load Bias
ds_read_b128 v[88:91], v27 offset:1088             // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
/* (d1,vc1,d0,vc0)=(2,0,1,0) */
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
/* (d1,vc1,d0,vc0)=(3,0,1,0) */
/* (d1,vc1,d0,vc0)=(4,0,0,0) */
/* (d1,vc1,d0,vc0)=(4,0,1,0) */
/* (d1,vc1,d0,vc0)=(5,0,0,0) */
/* (d1,vc1,d0,vc0)=(5,0,1,0) */
v_add_lshl_u32 v13, v12, v9, 1                     // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=9, coord0Vgpr=9 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+28], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+29], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+30], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+31], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+32], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+33], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+34], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+35], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+36], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+37], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+38], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+39], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+40], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+41], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+42], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+43], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+44], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+45], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+46], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+47], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+48], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+49], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+50], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+51], acc31          // copy acc to vreg[31]
v_accvgpr_read_b32 v[vgprValuC+52], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+53], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+54], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+55], acc35          // copy acc to vreg[35]
v_accvgpr_read_b32 v[vgprValuC+56], acc36          // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+57], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+58], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+59], acc39          // copy acc to vreg[39]
v_accvgpr_read_b32 v[vgprValuC+60], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+61], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+62], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+63], acc43          // copy acc to vreg[43]
v_accvgpr_read_b32 v[vgprValuC+64], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+65], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+66], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+67], acc47          // copy acc to vreg[47]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (2, 0, 0, 0), (2, 1, 0, 0), (3, 0, 0, 0), (3, 1, 0, 0), (4, 0, 0, 0), (4, 1, 0, 0), (5, 0, 0, 0), (5, 1, 0, 0)] */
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
v_pk_mul_f32 v[vgprValuC+48:vgprValuC+48+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+48:vgprValuC+48+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+50:vgprValuC+50+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+50:vgprValuC+50+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+52:vgprValuC+52+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+52:vgprValuC+52+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+54:vgprValuC+54+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+54:vgprValuC+54+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+56:vgprValuC+56+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+56:vgprValuC+56+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+58:vgprValuC+58+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+58:vgprValuC+58+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+60:vgprValuC+60+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+60:vgprValuC+60+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+62:vgprValuC+62+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+62:vgprValuC+62+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+64:vgprValuC+64+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+64:vgprValuC+64+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+66:vgprValuC+66+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+66:vgprValuC+66+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16

/* permlane16 row-byte delta already hoisted out of the batch preamble */

/* 16bit dwordx4: lane_group*8 already hoisted out of the batch preamble */

s_waitcnt lgkmcnt(2)                               // dscnt(2) = 4 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[80:81], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[82:83], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+22:vgprValuC+22+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[28:29], v[14:15]
v_mov_b64 v[30:31], v[16:17]

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 4 - 2 (bias) - 2 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[88:89], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[90:91], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+26:vgprValuC+26+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[32:33], v[14:15]
v_mov_b64 v[34:35], v[16:17]
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_5      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N0_end_3   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_6     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+20], v[vgprValuC+21] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+22], v[vgprValuC+23] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+24], v[vgprValuC+25] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+26], v[vgprValuC+27] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_12              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_12:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_12              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_12              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_12:
label_align8_n_done_12:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_6              // skip scalar fallback
label_subtile_scalar_fallback_6:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_13              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_13:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_13              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_13              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_13:
label_align8_n_done_13:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_6:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N0_end_3:  /// end of N group blockIdxN=0 (M cbranch target)
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], v[80:81], v[vgprValuC+28:vgprValuC+28+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], v[82:83], v[vgprValuC+30:vgprValuC+30+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+30:vgprValuC+30+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[36:37], v[14:15]
v_mov_b64 v[38:39], v[16:17]
v_pk_mul_f32 v[vgprValuC+32:vgprValuC+32+1], v[88:89], v[vgprValuC+32:vgprValuC+32+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+34:vgprValuC+34+1], v[90:91], v[vgprValuC+34:vgprValuC+34+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+32:vgprValuC+32+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+34:vgprValuC+34+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[40:41], v[14:15]
v_mov_b64 v[42:43], v[16:17]
s_mul_i32 s72, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_5      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N1_end_3   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_7     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+28], v[vgprValuC+29] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+30], v[vgprValuC+31] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+32], v[vgprValuC+33] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+34], v[vgprValuC+35] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_14              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_14:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_14              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_14              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_14:
label_align8_n_done_14:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_7              // skip scalar fallback
label_subtile_scalar_fallback_7:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+28], v[vgprValuC+29] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+30], v[vgprValuC+31] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_15              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_15:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_15              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_15              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_15:
label_align8_n_done_15:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_7:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N1_end_3:  /// end of N group blockIdxN=1 (M cbranch target)
v_pk_mul_f32 v[vgprValuC+36:vgprValuC+36+1], v[80:81], v[vgprValuC+36:vgprValuC+36+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+38:vgprValuC+38+1], v[82:83], v[vgprValuC+38:vgprValuC+38+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+36:vgprValuC+36+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+38:vgprValuC+38+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[44:45], v[14:15]
v_mov_b64 v[46:47], v[16:17]
v_pk_mul_f32 v[vgprValuC+40:vgprValuC+40+1], v[88:89], v[vgprValuC+40:vgprValuC+40+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+42:vgprValuC+42+1], v[90:91], v[vgprValuC+42:vgprValuC+42+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+40:vgprValuC+40+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+42:vgprValuC+42+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[48:49], v[14:15]
v_mov_b64 v[50:51], v[16:17]
s_mul_i32 s72, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // quick-exit: clamped > 32? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_5      // quick-exit: N OOB at blockIdxN=2, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N2_end_3   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_8     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+36], v[vgprValuC+37] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+38], v[vgprValuC+39] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+40], v[vgprValuC+41] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+42], v[vgprValuC+43] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_16              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_16:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // clamped > 48? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_16              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_16              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_16:
label_align8_n_done_16:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_8              // skip scalar fallback
label_subtile_scalar_fallback_8:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+36], v[vgprValuC+37] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+38], v[vgprValuC+39] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_17              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_17:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // clamped > 48? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_17              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_17              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_17:
label_align8_n_done_17:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_8:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N2_end_3:  /// end of N group blockIdxN=2 (M cbranch target)
v_pk_mul_f32 v[vgprValuC+44:vgprValuC+44+1], v[80:81], v[vgprValuC+44:vgprValuC+44+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+46:vgprValuC+46+1], v[82:83], v[vgprValuC+46:vgprValuC+46+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+44:vgprValuC+44+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+46:vgprValuC+46+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[52:53], v[14:15]
v_mov_b64 v[54:55], v[16:17]
v_pk_mul_f32 v[vgprValuC+48:vgprValuC+48+1], v[88:89], v[vgprValuC+48:vgprValuC+48+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+50:vgprValuC+50+1], v[90:91], v[vgprValuC+50:vgprValuC+50+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+48:vgprValuC+48+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+50:vgprValuC+50+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[56:57], v[14:15]
v_mov_b64 v[58:59], v[16:17]
s_mul_i32 s72, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // quick-exit: clamped > 48? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_5      // quick-exit: N OOB at blockIdxN=3, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N3_end_3   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_9     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+44], v[vgprValuC+45] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+46], v[vgprValuC+47] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+48], v[vgprValuC+49] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+50], v[vgprValuC+51] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_18              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_18:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 64             // clamped > 64? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_18              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_18              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_18:
label_align8_n_done_18:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_9              // skip scalar fallback
label_subtile_scalar_fallback_9:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+44], v[vgprValuC+45] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+46], v[vgprValuC+47] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_19              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_19:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 64             // clamped > 64? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_19              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_19              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_19:
label_align8_n_done_19:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_9:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N3_end_3:  /// end of N group blockIdxN=3 (M cbranch target)
v_pk_mul_f32 v[vgprValuC+52:vgprValuC+52+1], v[80:81], v[vgprValuC+52:vgprValuC+52+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+54:vgprValuC+54+1], v[82:83], v[vgprValuC+54:vgprValuC+54+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+52:vgprValuC+52+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+54:vgprValuC+54+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[60:61], v[14:15]
v_mov_b64 v[62:63], v[16:17]
v_pk_mul_f32 v[vgprValuC+56:vgprValuC+56+1], v[88:89], v[vgprValuC+56:vgprValuC+56+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+58:vgprValuC+58+1], v[90:91], v[vgprValuC+58:vgprValuC+58+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+56:vgprValuC+56+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+58:vgprValuC+58+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[64:65], v[14:15]
v_mov_b64 v[66:67], v[16:17]
s_mul_i32 s72, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 64             // quick-exit: clamped > 64? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_5      // quick-exit: N OOB at blockIdxN=4, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N4_end_3   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_10    // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+52], v[vgprValuC+53] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+54], v[vgprValuC+55] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+56], v[vgprValuC+57] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+58], v[vgprValuC+59] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_20              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_20:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 80             // clamped > 80? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_20              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_20              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_20:
label_align8_n_done_20:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_10             // skip scalar fallback
label_subtile_scalar_fallback_10:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+52], v[vgprValuC+53] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+54], v[vgprValuC+55] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_21              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_21:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 80             // clamped > 80? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_21              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_21              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_21:
label_align8_n_done_21:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_10:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N4_end_3:  /// end of N group blockIdxN=4 (M cbranch target)
v_pk_mul_f32 v[vgprValuC+60:vgprValuC+60+1], v[80:81], v[vgprValuC+60:vgprValuC+60+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+62:vgprValuC+62+1], v[82:83], v[vgprValuC+62:vgprValuC+62+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+60:vgprValuC+60+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+62:vgprValuC+62+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[68:69], v[14:15]
v_mov_b64 v[70:71], v[16:17]
v_pk_mul_f32 v[vgprValuC+64:vgprValuC+64+1], v[88:89], v[vgprValuC+64:vgprValuC+64+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+66:vgprValuC+66+1], v[90:91], v[vgprValuC+66:vgprValuC+66+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+64:vgprValuC+64+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+66:vgprValuC+66+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[72:73], v[14:15]
v_mov_b64 v[74:75], v[16:17]
s_mul_i32 s72, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 80             // quick-exit: clamped > 80? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_5      // quick-exit: N OOB at blockIdxN=5, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N5_end_3   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_11    // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+60], v[vgprValuC+61] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+62], v[vgprValuC+63] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+64], v[vgprValuC+65] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+66], v[vgprValuC+67] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_22              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_22:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 96             // clamped > 96? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_22              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_22              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_22:
label_align8_n_done_22:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_11             // skip scalar fallback
label_subtile_scalar_fallback_11:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+60], v[vgprValuC+61] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+62], v[vgprValuC+63] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_23              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_23:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 96             // clamped > 96? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_23              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_23              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_23:
label_align8_n_done_23:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_11:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N5_end_3:  /// end of N group blockIdxN=5 (M cbranch target)
label_subtile_all_stores_end_5:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End_3                            // jump to end
label_GW_B0_FD0_VW4_GSU1_NonEdgeEnd_2:
label_GW_B0_FD0_VW4_GSU1_Then_2:
// edge store (deferred)
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW4_Then_Deferred_3, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_5             // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_3
label_ThenDeferredDir_5:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_3
/* ============================================================ */
/*  Edge store B0 FD0 VW4 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW4_Then_Deferred_Return_3:
// jump to end
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_End_3, 4                   // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_5       // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_End_3
label_ThenDeferredReturnDir_5:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_End_3
label_GW_B0_FD0_VW4_GSU1_Else_2:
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
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_End_3, 4                   // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_4       // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_End_3
label_ThenDeferredReturnDir_4:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_End_3
label_GW_B1_GSU1:
label_GW_B1_FD0_GSU1:

/* Edge/NonEdge store path check (M): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s64, 127, s[sgprSizeI]                   // s64 = s[sgprSizeI] % 128
s_add_u32 s65, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s65                // wg0 >= nwg0-1 ?
s_cselect_b32 s64, s64, 0                          // myRem = last WG ? rem : 0
s_and_b32 s64, s64, 7                              // myRem % 8 (subtile alignment check)
s_cmpk_gt_u32 s64, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B1_FD0_VW4_GSU1_Else       // jump to edge if not subtile-aligned

/* Edge/NonEdge store path check (N (isSize1)): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_mul_hi_u32 s67, s[sgprSizeJ], 89478486           // STATIC_DIV: divisor=96
s_mul_i32 s66, s[sgprSizeJ], 89478486              // tmp = dividend * magic
s_lshr_b64 s[66:67], s[66:67], 33                  // tmp = (dividend * magic) >> shift
s_mov_b32 s65, s66                                 // quotient
s_mul_i32 s66, s65, 96                             // quotient*divisor
s_sub_u32 s64, s[sgprSizeJ], s66                   // rReg = dividend - quotient*divisor
s_add_u32 s65, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s65                // wg1 >= nwg1-1 ?
s_cselect_b32 s64, s64, 0                          // myRem = last WG ? rem : 0
s_and_b32 s64, s64, 0                              // myRem % 1 (subtile alignment check)
s_cmpk_gt_u32 s64, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B1_FD0_VW4_GSU1_Then       // jump to edge if not subtile-aligned
label_GW_B1_FD0_VW4_GSU1_NonEdge:
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_To_Activation_Gelu_VW4_2_beta_1_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_To_Activation_Relu_VW4_2_beta_1_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_To_Activation_Sigmoid_VW4_2_beta_1_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_To_Activation_Silu_VW4_2_beta_1_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_To_Activation_Clamp_VW4_2_beta_1_1 // Branch if true
label_To_Activation_None_VW4_2_beta_1_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_None_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_4
label_To_Activation_Gelu_VW4_2_beta_1_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Gelu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_4
label_To_Activation_Relu_VW4_2_beta_1_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Relu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_4
label_To_Activation_Sigmoid_VW4_2_beta_1_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Sigmoid_VW4_2, 4   // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_4
label_To_Activation_Silu_VW4_2_beta_1_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Silu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_4
label_To_Activation_Clamp_VW4_2_beta_1_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Clamp_VW4_2, 4     // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_4
label_ActivationSetPCAddrEnd_4:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=12 */

/* UseSubtileImpl NonEdge guards: numValidD1Steps (MatrixInstM=16) and numValid16NBlocks */
v_readfirstlane_b32 s64, v[vgprSerial]             // lane 0 serial of this wave
s_lshr_b32 s64, s64, 6                             // waveId = serial >> 6
s_and_b32 s64, s64, 3                              // waveIdM = waveId & (numWavesM-1=3)
/* M-guard: numValidD1Steps = min(ceil(max(validM-waveBase,0)/16), MIWaveTile[0]=2) */
s_mul_i32 s[sgprSubtileMGuard], s[sgprWorkGroup0], 128 // WG0 * MT0
s_mul_i32 s64, s64, 32                             // waveBase = waveIdM * waveGroupM(32)
s_add_u32 s64, s64, s[sgprSubtileMGuard]           // totalMOffset = waveBase + WG0*MT0
s_sub_u32 s[sgprSubtileMGuard], s[sgprSizeI], s64  // validM_wave = SizeI - totalMOffset; SCC=1 if OOB
s_cselect_b32 s[sgprSubtileMGuard], 0, s[sgprSubtileMGuard] // remainder = 0 if OOB
s_min_u32 s64, s[sgprSubtileMGuard], 32            // validM_wave = min(remainder, waveGroupM=32) (precomputed for exec mask)
s_add_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 15 // ceil: remainder + (16-1)
s_lshr_b32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 4 // numValidD1Steps = ceil(remainder / 16)
s_min_u32 s[sgprSubtileMGuard], s[sgprSubtileMGuard], 2 // clamp to MIWaveTile[0]=2
/* N-guard: numValid16NBlocks = min(max(validN-waveBaseN,0), waveSpanN=96) >> 4 */
s_mul_i32 s[sgprSubtileNGuard], s[sgprWorkGroup1], 96 // WG1 * MT1
s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], s[sgprSubtileNGuard] // validN = SizeJ - WG1*MT1
s_sub_u32 s65, s[sgprSubtileNGuard], 96            // validN_wave - waveSpanN; SCC=1 if validN_wave < waveSpanN
s_cselect_b32 s[sgprSubtileNGuard], s[sgprSubtileNGuard], 96 // min(validN_wave, waveSpanN)
/* SubtileStoreAlign8: SubtileNGuard stores clamped (not >>4) for arbitrary N mask */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (2,0,0,0:vw4); (2,1,0,0:vw4); (3,0,0,0:vw4); (3,1,0,0:vw4); (4,0,0,0:vw4); (4,1,0,0:vw4); (5,0,0,0:vw4); (5,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v11, v9, 1                     // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=9, coord0Vgpr=9 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[76:77], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v27, v9, s72
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[80:83], v27 offset:0                // load Bias
ds_read_b128 v[84:87], v27 offset:1024             // load scaleAlpha
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // subtile C load: numMBlocks > d0=1?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[78:79], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:32 // load C
ds_read_b128 v[88:91], v27 offset:64               // load Bias
ds_read_b128 v[92:95], v27 offset:1088             // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // subtile C load: clamped > 16?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s72, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[96:97], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // subtile C load: numMBlocks > d0=1?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[98:99], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:32 // load C
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // subtile C load: clamped > 32?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s72, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[100:101], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
/* (d1,vc1,d0,vc0)=(2,0,1,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // subtile C load: numMBlocks > d0=1?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[102:103], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:32 // load C
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // subtile C load: clamped > 48?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s72, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[104:105], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
/* (d1,vc1,d0,vc0)=(3,0,1,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // subtile C load: numMBlocks > d0=1?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[106:107], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:32 // load C
/* (d1,vc1,d0,vc0)=(4,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 64             // subtile C load: clamped > 64?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s72, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[108:109], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
/* (d1,vc1,d0,vc0)=(4,0,1,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // subtile C load: numMBlocks > d0=1?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[110:111], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:32 // load C
/* (d1,vc1,d0,vc0)=(5,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 80             // subtile C load: clamped > 80?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s72, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[112:113], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
/* (d1,vc1,d0,vc0)=(5,0,1,0) */
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // subtile C load: numMBlocks > d0=1?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[114:115], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:32 // load C
v_add_lshl_u32 v13, v12, v9, 1                     // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=9, coord0Vgpr=9 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+28], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+29], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+30], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+31], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+32], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+33], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+34], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+35], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+36], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+37], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+38], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+39], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+40], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+41], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+42], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+43], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+44], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+45], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+46], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+47], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+48], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+49], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+50], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+51], acc31          // copy acc to vreg[31]
v_accvgpr_read_b32 v[vgprValuC+52], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+53], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+54], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+55], acc35          // copy acc to vreg[35]
v_accvgpr_read_b32 v[vgprValuC+56], acc36          // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+57], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+58], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+59], acc39          // copy acc to vreg[39]
v_accvgpr_read_b32 v[vgprValuC+60], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+61], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+62], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+63], acc43          // copy acc to vreg[43]
v_accvgpr_read_b32 v[vgprValuC+64], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+65], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+66], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+67], acc47          // copy acc to vreg[47]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (2, 0, 0, 0), (2, 1, 0, 0), (3, 0, 0, 0), (3, 1, 0, 0), (4, 0, 0, 0), (4, 1, 0, 0), (5, 0, 0, 0), (5, 1, 0, 0)] */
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
v_pk_mul_f32 v[vgprValuC+48:vgprValuC+48+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+48:vgprValuC+48+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+50:vgprValuC+50+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+50:vgprValuC+50+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+52:vgprValuC+52+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+52:vgprValuC+52+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+54:vgprValuC+54+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+54:vgprValuC+54+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+56:vgprValuC+56+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+56:vgprValuC+56+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+58:vgprValuC+58+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+58:vgprValuC+58+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+60:vgprValuC+60+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+60:vgprValuC+60+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+62:vgprValuC+62+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+62:vgprValuC+62+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+64:vgprValuC+64+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+64:vgprValuC+64+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+66:vgprValuC+66+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+66:vgprValuC+66+1] op_sel_hi:[0,1,1] // *= alpha (pk)

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16

/* permlane16 row-byte delta already hoisted out of the batch preamble */

/* 16bit dwordx4: lane_group*8 already hoisted out of the batch preamble */

s_waitcnt lgkmcnt(2), vmcnt(11)                    // vlcnt(11) = 12 - 1 (beta) vscnt(0) dscnt(2) = 4 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[84:85], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[86:87], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v76 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v76 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v77 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v77 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+22:vgprValuC+22+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[28:29], v[14:15]
v_mov_b64 v[30:31], v[16:17]

s_waitcnt lgkmcnt(0), vmcnt(10)                    // vlcnt(10) = 12 - 2 (beta) vscnt(0) dscnt(0) = 4 - 2 (bias) - 2 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[92:93], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[94:95], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v78 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v78 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v79 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v79 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+26:vgprValuC+26+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[32:33], v[14:15]
v_mov_b64 v[34:35], v[16:17]
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // quick-exit: clamped > 0? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=0, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N0_end_2   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback       // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+20], v[vgprValuC+21] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+22], v[vgprValuC+23] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+24], v[vgprValuC+25] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+26], v[vgprValuC+27] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done                 // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done                 // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full                 // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full:
label_align8_n_done:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired                // skip scalar fallback
label_subtile_scalar_fallback:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_1               // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_1:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_1               // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_1               // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_1:
label_align8_n_done_1:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N0_end_2:  /// end of N group blockIdxN=0 (M cbranch target)

s_waitcnt vmcnt(9)                                 // vlcnt(9) = 12 - 3 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], v[84:85], v[vgprValuC+28:vgprValuC+28+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], v[86:87], v[vgprValuC+30:vgprValuC+30+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v96 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+28], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v96 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+29], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v97 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+30], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v97 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+31], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+30:vgprValuC+30+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[36:37], v[14:15]
v_mov_b64 v[38:39], v[16:17]

s_waitcnt vmcnt(8)                                 // vlcnt(8) = 12 - 4 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+32:vgprValuC+32+1], v[92:93], v[vgprValuC+32:vgprValuC+32+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+34:vgprValuC+34+1], v[94:95], v[vgprValuC+34:vgprValuC+34+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v98 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+32], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v98 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+33], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v99 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+34], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v99 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+35], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+32:vgprValuC+32+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+34:vgprValuC+34+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[40:41], v[14:15]
v_mov_b64 v[42:43], v[16:17]
s_mul_i32 s72, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N1_end_2   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_1     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+28], v[vgprValuC+29] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+30], v[vgprValuC+31] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+32], v[vgprValuC+33] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+34], v[vgprValuC+35] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_2               // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_2:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_2               // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_2               // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_2:
label_align8_n_done_2:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_1              // skip scalar fallback
label_subtile_scalar_fallback_1:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+28], v[vgprValuC+29] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+30], v[vgprValuC+31] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_3               // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_3:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_3               // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_3               // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_3:
label_align8_n_done_3:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_1:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N1_end_2:  /// end of N group blockIdxN=1 (M cbranch target)

s_waitcnt vmcnt(7)                                 // vlcnt(7) = 12 - 5 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+36:vgprValuC+36+1], v[84:85], v[vgprValuC+36:vgprValuC+36+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+38:vgprValuC+38+1], v[86:87], v[vgprValuC+38:vgprValuC+38+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v100 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+36], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v100 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+37], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v101 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+38], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v101 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+39], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+36:vgprValuC+36+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+38:vgprValuC+38+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[44:45], v[14:15]
v_mov_b64 v[46:47], v[16:17]

s_waitcnt vmcnt(6)                                 // vlcnt(6) = 12 - 6 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+40:vgprValuC+40+1], v[92:93], v[vgprValuC+40:vgprValuC+40+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+42:vgprValuC+42+1], v[94:95], v[vgprValuC+42:vgprValuC+42+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v102 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+40], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v102 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+41], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v103 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+42], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v103 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+43], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+40:vgprValuC+40+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+42:vgprValuC+42+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[48:49], v[14:15]
v_mov_b64 v[50:51], v[16:17]
s_mul_i32 s72, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // quick-exit: clamped > 32? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=2, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N2_end_2   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_2     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+36], v[vgprValuC+37] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+38], v[vgprValuC+39] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+40], v[vgprValuC+41] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+42], v[vgprValuC+43] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_4               // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_4:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // clamped > 48? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_4               // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_4               // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_4:
label_align8_n_done_4:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_2              // skip scalar fallback
label_subtile_scalar_fallback_2:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+36], v[vgprValuC+37] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+38], v[vgprValuC+39] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_5               // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_5:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // clamped > 48? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_5               // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_5               // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_5:
label_align8_n_done_5:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_2:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N2_end_2:  /// end of N group blockIdxN=2 (M cbranch target)

s_waitcnt vmcnt(5)                                 // vlcnt(5) = 12 - 7 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+44:vgprValuC+44+1], v[84:85], v[vgprValuC+44:vgprValuC+44+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+46:vgprValuC+46+1], v[86:87], v[vgprValuC+46:vgprValuC+46+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v104 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+44], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v104 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+45], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v105 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+46], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v105 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+47], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+44:vgprValuC+44+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+46:vgprValuC+46+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[52:53], v[14:15]
v_mov_b64 v[54:55], v[16:17]

s_waitcnt vmcnt(4)                                 // vlcnt(4) = 12 - 8 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+48:vgprValuC+48+1], v[92:93], v[vgprValuC+48:vgprValuC+48+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+50:vgprValuC+50+1], v[94:95], v[vgprValuC+50:vgprValuC+50+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v106 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+48], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v106 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+49], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v107 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+50], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v107 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+51], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+48:vgprValuC+48+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+50:vgprValuC+50+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[56:57], v[14:15]
v_mov_b64 v[58:59], v[16:17]
s_mul_i32 s72, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 48             // quick-exit: clamped > 48? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=3, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N3_end_2   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_3     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+44], v[vgprValuC+45] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+46], v[vgprValuC+47] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+48], v[vgprValuC+49] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+50], v[vgprValuC+51] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_6               // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_6:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 64             // clamped > 64? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_6               // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_6               // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_6:
label_align8_n_done_6:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_3              // skip scalar fallback
label_subtile_scalar_fallback_3:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+44], v[vgprValuC+45] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+46], v[vgprValuC+47] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_7               // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_7:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 64             // clamped > 64? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_7               // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_7               // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_7:
label_align8_n_done_7:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_3:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N3_end_2:  /// end of N group blockIdxN=3 (M cbranch target)

s_waitcnt vmcnt(3)                                 // vlcnt(3) = 12 - 9 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+52:vgprValuC+52+1], v[84:85], v[vgprValuC+52:vgprValuC+52+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+54:vgprValuC+54+1], v[86:87], v[vgprValuC+54:vgprValuC+54+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v108 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+52], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v108 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+53], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v109 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+54], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v109 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+55], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+52:vgprValuC+52+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+54:vgprValuC+54+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[60:61], v[14:15]
v_mov_b64 v[62:63], v[16:17]

s_waitcnt vmcnt(2)                                 // vlcnt(2) = 12 - 10 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+56:vgprValuC+56+1], v[92:93], v[vgprValuC+56:vgprValuC+56+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+58:vgprValuC+58+1], v[94:95], v[vgprValuC+58:vgprValuC+58+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v110 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+56], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v110 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+57], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v111 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+58], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v111 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+59], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+56:vgprValuC+56+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+58:vgprValuC+58+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[64:65], v[14:15]
v_mov_b64 v[66:67], v[16:17]
s_mul_i32 s72, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 64             // quick-exit: clamped > 64? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=4, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N4_end_2   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_4     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+52], v[vgprValuC+53] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+54], v[vgprValuC+55] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+56], v[vgprValuC+57] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+58], v[vgprValuC+59] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_8               // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_8:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 80             // clamped > 80? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_8               // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_8               // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_8:
label_align8_n_done_8:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_4              // skip scalar fallback
label_subtile_scalar_fallback_4:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+52], v[vgprValuC+53] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+54], v[vgprValuC+55] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_9               // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_9:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 80             // clamped > 80? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_9               // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_9               // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_9:
label_align8_n_done_9:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_4:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N4_end_2:  /// end of N group blockIdxN=4 (M cbranch target)

s_waitcnt vmcnt(1)                                 // vlcnt(1) = 12 - 11 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+60:vgprValuC+60+1], v[84:85], v[vgprValuC+60:vgprValuC+60+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+62:vgprValuC+62+1], v[86:87], v[vgprValuC+62:vgprValuC+62+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v112 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+60], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v112 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+61], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v113 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+62], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v113 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+63], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+60:vgprValuC+60+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+62:vgprValuC+62+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[68:69], v[14:15]
v_mov_b64 v[70:71], v[16:17]

s_waitcnt vmcnt(0)                                 // vlcnt(0) = 12 - 12 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+64:vgprValuC+64+1], v[92:93], v[vgprValuC+64:vgprValuC+64+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+66:vgprValuC+66+1], v[94:95], v[vgprValuC+66:vgprValuC+66+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v114 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+64], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v114 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+65], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v115 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+66], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v115 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+67], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+64:vgprValuC+64+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+66:vgprValuC+66+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[72:73], v[14:15]
v_mov_b64 v[74:75], v[16:17]
s_mul_i32 s72, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s72        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 80             // quick-exit: clamped > 80? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=5, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_store_N5_end_2   // quick-exit: M OOB at blockIdxM=0, skip rest of N group
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // paired store: both M-blocks valid? (MGuard > 1)
s_cbranch_scc0 label_subtile_scalar_fallback_5     // only d0=0 valid -> scalar fallback

/* bf16 paired dwordx4 store tt0=0 (sba=0+sba=1): pack 8 f32 accvgprs -> 4 bf16 dwords */
v_cvt_pk_bf16_f32 v20, v[vgprValuC+60], v[vgprValuC+61] // sba=0 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+62], v[vgprValuC+63] // sba=0 tt0=0[2:3] -> bf16
v_cvt_pk_bf16_f32 v22, v[vgprValuC+64], v[vgprValuC+65] // sba=1 tt0=0[0:1] -> bf16
v_cvt_pk_bf16_f32 v23, v[vgprValuC+66], v[vgprValuC+67] // sba=1 tt0=0[2:3] -> bf16
v_add_u32 v26, v13, v24                            // adjusted D addr = addrDVgpr + (lane_group&1)*12rows
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 2              // SubtileMGuard > 2? (block fully interior)
s_cbranch_scc1 label_align8_m_done_10              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 1                             // validM_wave * 2
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_10:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 96             // clamped > 96? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_10              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_10              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_10:
label_align8_n_done_10:

/* v_permlane16_swap_b32: cross-lane assembly (no ds_bpermute) */
v_permlane16_swap_b32 v20, v22                     // swap dwords 0↔2
v_permlane16_swap_b32 v21, v23                     // swap dwords 1↔3
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_dwordx4: write 8 16bit values (4 dwords, 2-aligned src) */
buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // 16bit paired dwordx4 store tt0=0,1
s_mov_b64 exec, -1                                 // restore exec
s_nop 0                                            // 1 wait state: WAR hazard between store src and next pack dst
s_branch label_subtile_after_paired_5              // skip scalar fallback
label_subtile_scalar_fallback_5:  /// scalar fallback for d0=0 when d0=1 is OOB

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v22, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v23, v22, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v22, 1, v23                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v22, v22, v25                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s72, s[sgprWorkGroup0], 256              // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v22, v22, s72                            // vaddr += wg0_M_off
v_lshrrev_b32 v23, 6, v[vgprSerial]                // waveId = Serial >> 6
v_and_b32 v23, 3, v23                              // waveId0 = waveId & 3
s_mov_b32 s72, 64                                  // waveM_stride_bpe=64
v_mul_lo_u32 v23, v23, s72                         // wave_M_off = waveId0 * 64
v_add_u32 v22, v22, v23                            // vaddr += wave_M_off
v_cvt_pk_bf16_f32 v20, v[vgprValuC+60], v[vgprValuC+61] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v21, v[vgprValuC+62], v[vgprValuC+63] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[72:73], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_11              // interior M block -> mask stays -1
s_lshl_b32 s74, s64, 2                             // validM_wave * 4
s_sub_u32 s74, 64, s74                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[72:73], -1, s74                       // M mask = -1 >> shiftAmt
label_align8_m_done_11:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 96             // clamped > 96? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_11              // interior N block -> mask unchanged
s_and_b32 s74, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_11              // partialN==0 -> full 16-col block
s_lshl_b32 s74, 1, s74                             // 1 << partialN
s_sub_u32 s74, s74, 1                              // (1 << partialN) - 1
s_lshl_b32 s75, s74, 16                            // replicate to hi16
s_or_b32 s74, s74, s75                             // N mask word = lo16 | hi16
s_and_b32 s72, s72, s74                            // mask_lo &= N mask
s_and_b32 s73, s73, s74                            // mask_hi &= N mask
label_align8_n_full_11:
label_align8_n_done_11:
s_mov_b64 exec, s[72:73]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[20:21], v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_after_paired_5:  /// after paired/fallback store tt0=1
label_subtile_skip_store_N5_end_2:  /// end of N group blockIdxN=5 (M cbranch target)
label_subtile_all_stores_end_4:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End_3                            // jump to end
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
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_End_3, 4                   // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_3       // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_End_3
label_ThenDeferredReturnDir_3:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_End_3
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
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_End_3, 4                   // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_2       // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_End_3
label_ThenDeferredReturnDir_2:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_End_3
label_SK_Partials_3:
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
s_branch label_GW_End_3                            // jump to end
label_GW_End_3:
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

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=28 */
s_mov_b64 s[sgprSrdWS:sgprSrdWS+1], s[sgprAddressWS:sgprAddressWS+1]
s_mov_b32 s[sgprSrdWS+2], BufferOOB
s_mov_b32 s[sgprSrdWS+3], Srd127_96

s_mul_i32 s64, 0xc000, s73                         // Offset to correct partials tile (low word)
s_mul_hi_u32 s72, 0xc000, s73                      // partials tile offset (high word) for 64-bit SRD
s_add_u32 s[sgprSrdWS+0], s[sgprSrdWS+0], s64      // add lo to SRD
s_addc_u32 s[sgprSrdWS+1], s[sgprSrdWS+1], s72     // add hi (offset high word + lo carry) to SRD
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 */

/******************************************/
/* Fixup Batch #0 (d1,d0,vc1,vc0) =       */
/*      (0,0,0,0:vw4); (0,1,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (2,0,0,0:vw4); (2,1,0,0:vw4); (3,0,0,0:vw4); (3,1,0,0:vw4); (4,0,0,0:vw4); (4,1,0,0:vw4); (5,0,0,0:vw4); (5,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_lshlrev_b32 v19, 4, v[vgprSerial]                // v19 = v[vgprSerial] * 16
s_mov_b32 s64, 0                                   // Init sgpr offset
buffer_load_dwordx4 v[76:79], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_load_dwordx4 v[80:83], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_load_dwordx4 v[84:87], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_load_dwordx4 v[88:91], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_load_dwordx4 v[92:95], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_load_dwordx4 v[96:99], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_load_dwordx4 v[100:103], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_load_dwordx4 v[104:107], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_load_dwordx4 v[108:111], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_load_dwordx4 v[112:115], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_load_dwordx4 v[116:119], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_load_dwordx4 v[120:123], v19, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // load WS
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+28], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+29], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+30], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+31], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+32], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+33], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+34], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+35], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+36], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+37], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+38], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+39], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+40], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+41], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+42], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+43], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+44], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+45], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+46], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+47], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+48], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+49], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+50], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+51], acc31          // copy acc to vreg[31]
v_accvgpr_read_b32 v[vgprValuC+52], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+53], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+54], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+55], acc35          // copy acc to vreg[35]
v_accvgpr_read_b32 v[vgprValuC+56], acc36          // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+57], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+58], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+59], acc39          // copy acc to vreg[39]
v_accvgpr_read_b32 v[vgprValuC+60], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+61], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+62], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+63], acc43          // copy acc to vreg[43]
v_accvgpr_read_b32 v[vgprValuC+64], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+65], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+66], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+67], acc47          // copy acc to vreg[47]
s_nop 1                                            // 2 wait states required before reading vgpr

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16

s_waitcnt vmcnt(11)                                // wait C (interleaved) 11 = 12 - 0 + 0 - 1
v_add_f32 v[vgprValuC+20], v[vgprValuC+20], v76    // accum partials
v_add_f32 v[vgprValuC+21], v[vgprValuC+21], v77    // accum partials
v_add_f32 v[vgprValuC+22], v[vgprValuC+22], v78    // accum partials
v_add_f32 v[vgprValuC+23], v[vgprValuC+23], v79    // accum partials

s_waitcnt vmcnt(10)                                // wait C (interleaved) 10 = 12 - 1 + 0 - 1
v_add_f32 v[vgprValuC+24], v[vgprValuC+24], v80    // accum partials
v_add_f32 v[vgprValuC+25], v[vgprValuC+25], v81    // accum partials
v_add_f32 v[vgprValuC+26], v[vgprValuC+26], v82    // accum partials
v_add_f32 v[vgprValuC+27], v[vgprValuC+27], v83    // accum partials

s_waitcnt vmcnt(9)                                 // wait C (interleaved) 9 = 12 - 2 + 0 - 1
v_add_f32 v[vgprValuC+28], v[vgprValuC+28], v84    // accum partials
v_add_f32 v[vgprValuC+29], v[vgprValuC+29], v85    // accum partials
v_add_f32 v[vgprValuC+30], v[vgprValuC+30], v86    // accum partials
v_add_f32 v[vgprValuC+31], v[vgprValuC+31], v87    // accum partials

s_waitcnt vmcnt(8)                                 // wait C (interleaved) 8 = 12 - 3 + 0 - 1
v_add_f32 v[vgprValuC+32], v[vgprValuC+32], v88    // accum partials
v_add_f32 v[vgprValuC+33], v[vgprValuC+33], v89    // accum partials
v_add_f32 v[vgprValuC+34], v[vgprValuC+34], v90    // accum partials
v_add_f32 v[vgprValuC+35], v[vgprValuC+35], v91    // accum partials

s_waitcnt vmcnt(7)                                 // wait C (interleaved) 7 = 12 - 4 + 0 - 1
v_add_f32 v[vgprValuC+36], v[vgprValuC+36], v92    // accum partials
v_add_f32 v[vgprValuC+37], v[vgprValuC+37], v93    // accum partials
v_add_f32 v[vgprValuC+38], v[vgprValuC+38], v94    // accum partials
v_add_f32 v[vgprValuC+39], v[vgprValuC+39], v95    // accum partials

s_waitcnt vmcnt(6)                                 // wait C (interleaved) 6 = 12 - 5 + 0 - 1
v_add_f32 v[vgprValuC+40], v[vgprValuC+40], v96    // accum partials
v_add_f32 v[vgprValuC+41], v[vgprValuC+41], v97    // accum partials
v_add_f32 v[vgprValuC+42], v[vgprValuC+42], v98    // accum partials
v_add_f32 v[vgprValuC+43], v[vgprValuC+43], v99    // accum partials

s_waitcnt vmcnt(5)                                 // wait C (interleaved) 5 = 12 - 6 + 0 - 1
v_add_f32 v[vgprValuC+44], v[vgprValuC+44], v100   // accum partials
v_add_f32 v[vgprValuC+45], v[vgprValuC+45], v101   // accum partials
v_add_f32 v[vgprValuC+46], v[vgprValuC+46], v102   // accum partials
v_add_f32 v[vgprValuC+47], v[vgprValuC+47], v103   // accum partials

s_waitcnt vmcnt(4)                                 // wait C (interleaved) 4 = 12 - 7 + 0 - 1
v_add_f32 v[vgprValuC+48], v[vgprValuC+48], v104   // accum partials
v_add_f32 v[vgprValuC+49], v[vgprValuC+49], v105   // accum partials
v_add_f32 v[vgprValuC+50], v[vgprValuC+50], v106   // accum partials
v_add_f32 v[vgprValuC+51], v[vgprValuC+51], v107   // accum partials

s_waitcnt vmcnt(3)                                 // wait C (interleaved) 3 = 12 - 8 + 0 - 1
v_add_f32 v[vgprValuC+52], v[vgprValuC+52], v108   // accum partials
v_add_f32 v[vgprValuC+53], v[vgprValuC+53], v109   // accum partials
v_add_f32 v[vgprValuC+54], v[vgprValuC+54], v110   // accum partials
v_add_f32 v[vgprValuC+55], v[vgprValuC+55], v111   // accum partials

s_waitcnt vmcnt(2)                                 // wait C (interleaved) 2 = 12 - 9 + 0 - 1
v_add_f32 v[vgprValuC+56], v[vgprValuC+56], v112   // accum partials
v_add_f32 v[vgprValuC+57], v[vgprValuC+57], v113   // accum partials
v_add_f32 v[vgprValuC+58], v[vgprValuC+58], v114   // accum partials
v_add_f32 v[vgprValuC+59], v[vgprValuC+59], v115   // accum partials

s_waitcnt vmcnt(1)                                 // wait C (interleaved) 1 = 12 - 10 + 0 - 1
v_add_f32 v[vgprValuC+60], v[vgprValuC+60], v116   // accum partials
v_add_f32 v[vgprValuC+61], v[vgprValuC+61], v117   // accum partials
v_add_f32 v[vgprValuC+62], v[vgprValuC+62], v118   // accum partials
v_add_f32 v[vgprValuC+63], v[vgprValuC+63], v119   // accum partials

s_waitcnt vmcnt(0)                                 // wait C (interleaved) 0 = 12 - 11 + 0 - 1
v_add_f32 v[vgprValuC+64], v[vgprValuC+64], v120   // accum partials
v_add_f32 v[vgprValuC+65], v[vgprValuC+65], v121   // accum partials
v_add_f32 v[vgprValuC+66], v[vgprValuC+66], v122   // accum partials
v_add_f32 v[vgprValuC+67], v[vgprValuC+67], v123   // accum partials
v_accvgpr_write_b32 acc0, v[vgprValuC+20]          // copy vreg[0] to acc
v_accvgpr_write_b32 acc1, v[vgprValuC+21]          // copy vreg[1] to acc
v_accvgpr_write_b32 acc2, v[vgprValuC+22]          // copy vreg[2] to acc
v_accvgpr_write_b32 acc3, v[vgprValuC+23]          // copy vreg[3] to acc
v_accvgpr_write_b32 acc4, v[vgprValuC+24]          // copy vreg[4] to acc
v_accvgpr_write_b32 acc5, v[vgprValuC+25]          // copy vreg[5] to acc
v_accvgpr_write_b32 acc6, v[vgprValuC+26]          // copy vreg[6] to acc
v_accvgpr_write_b32 acc7, v[vgprValuC+27]          // copy vreg[7] to acc
v_accvgpr_write_b32 acc8, v[vgprValuC+28]          // copy vreg[8] to acc
v_accvgpr_write_b32 acc9, v[vgprValuC+29]          // copy vreg[9] to acc
v_accvgpr_write_b32 acc10, v[vgprValuC+30]         // copy vreg[10] to acc
v_accvgpr_write_b32 acc11, v[vgprValuC+31]         // copy vreg[11] to acc
v_accvgpr_write_b32 acc12, v[vgprValuC+32]         // copy vreg[12] to acc
v_accvgpr_write_b32 acc13, v[vgprValuC+33]         // copy vreg[13] to acc
v_accvgpr_write_b32 acc14, v[vgprValuC+34]         // copy vreg[14] to acc
v_accvgpr_write_b32 acc15, v[vgprValuC+35]         // copy vreg[15] to acc
v_accvgpr_write_b32 acc16, v[vgprValuC+36]         // copy vreg[16] to acc
v_accvgpr_write_b32 acc17, v[vgprValuC+37]         // copy vreg[17] to acc
v_accvgpr_write_b32 acc18, v[vgprValuC+38]         // copy vreg[18] to acc
v_accvgpr_write_b32 acc19, v[vgprValuC+39]         // copy vreg[19] to acc
v_accvgpr_write_b32 acc20, v[vgprValuC+40]         // copy vreg[20] to acc
v_accvgpr_write_b32 acc21, v[vgprValuC+41]         // copy vreg[21] to acc
v_accvgpr_write_b32 acc22, v[vgprValuC+42]         // copy vreg[22] to acc
v_accvgpr_write_b32 acc23, v[vgprValuC+43]         // copy vreg[23] to acc
v_accvgpr_write_b32 acc24, v[vgprValuC+44]         // copy vreg[24] to acc
v_accvgpr_write_b32 acc25, v[vgprValuC+45]         // copy vreg[25] to acc
v_accvgpr_write_b32 acc26, v[vgprValuC+46]         // copy vreg[26] to acc
v_accvgpr_write_b32 acc27, v[vgprValuC+47]         // copy vreg[27] to acc
v_accvgpr_write_b32 acc28, v[vgprValuC+48]         // copy vreg[28] to acc
v_accvgpr_write_b32 acc29, v[vgprValuC+49]         // copy vreg[29] to acc
v_accvgpr_write_b32 acc30, v[vgprValuC+50]         // copy vreg[30] to acc
v_accvgpr_write_b32 acc31, v[vgprValuC+51]         // copy vreg[31] to acc
v_accvgpr_write_b32 acc32, v[vgprValuC+52]         // copy vreg[32] to acc
v_accvgpr_write_b32 acc33, v[vgprValuC+53]         // copy vreg[33] to acc
v_accvgpr_write_b32 acc34, v[vgprValuC+54]         // copy vreg[34] to acc
v_accvgpr_write_b32 acc35, v[vgprValuC+55]         // copy vreg[35] to acc
v_accvgpr_write_b32 acc36, v[vgprValuC+56]         // copy vreg[36] to acc
v_accvgpr_write_b32 acc37, v[vgprValuC+57]         // copy vreg[37] to acc
v_accvgpr_write_b32 acc38, v[vgprValuC+58]         // copy vreg[38] to acc
v_accvgpr_write_b32 acc39, v[vgprValuC+59]         // copy vreg[39] to acc
v_accvgpr_write_b32 acc40, v[vgprValuC+60]         // copy vreg[40] to acc
v_accvgpr_write_b32 acc41, v[vgprValuC+61]         // copy vreg[41] to acc
v_accvgpr_write_b32 acc42, v[vgprValuC+62]         // copy vreg[42] to acc
v_accvgpr_write_b32 acc43, v[vgprValuC+63]         // copy vreg[43] to acc
v_accvgpr_write_b32 acc44, v[vgprValuC+64]         // copy vreg[44] to acc
v_accvgpr_write_b32 acc45, v[vgprValuC+65]         // copy vreg[45] to acc
v_accvgpr_write_b32 acc46, v[vgprValuC+66]         // copy vreg[46] to acc
v_accvgpr_write_b32 acc47, v[vgprValuC+67]         // copy vreg[47] to acc
s_nop 1                                            // 2 wait states required before reading vgpr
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

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=12 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1); (0,0,0,2:vw1); (0,0,0,3:vw1); (0,1,0,0:vw1); (0,1,0,1:vw1); (0,1,0,2:vw1); (0,1,0,3:vw1); (1,0,0,0:vw1); (1,0,0,1:vw1); (1,0,0,2:vw1); (1,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v16, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v35, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v35, v16, v35, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v36, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v36, v16, v36, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v37, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v16, v37, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v38, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v38, v16, v38, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v39, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v39, v16, v39, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v40, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v16, v40, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v41, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v41, v16, v41, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v42, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v16, v42, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v43, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v43, v16, v43, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v44, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v16, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v16, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v46, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v16, v46, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+9], acc1            // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+17], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+18], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+19], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+20], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+21], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+22], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+23], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+24], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+25], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+26], acc11          // copy acc to vreg[11]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3), (0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, 2), (0, 1, 0, 3), (1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 0, 2), (1, 0, 0, 3)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v13, v35, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v17, v36, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v25, v37, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v26, v38, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v27, v39, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v28, v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v29, v41, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v30, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v31, v43, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v32, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v33, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v34, v46, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (1,1,0,0:vw1); (1,1,0,1:vw1); (1,1,0,2:vw1); (1,1,0,3:vw1); (2,0,0,0:vw1); (2,0,0,1:vw1); (2,0,0,2:vw1); (2,0,0,3:vw1); (2,1,0,0:vw1); (2,1,0,1:vw1); (2,1,0,2:vw1); (2,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v16, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v35, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v35, v16, v35, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v36, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v36, v16, v36, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v37, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v16, v37, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v38, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v38, v16, v38, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v39, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v39, v16, v39, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v40, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v16, v40, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v41, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v41, v16, v41, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v42, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v16, v42, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v43, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v43, v16, v43, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v44, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v16, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v16, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v46, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v16, v46, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc12           // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+9], acc13           // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+17], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+18], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+19], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+20], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+21], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+22], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+23], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+24], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+25], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+26], acc23          // copy acc to vreg[23]

/* rC *= alpha batchElements=[(1, 1, 0, 0), (1, 1, 0, 1), (1, 1, 0, 2), (1, 1, 0, 3), (2, 0, 0, 0), (2, 0, 0, 1), (2, 0, 0, 2), (2, 0, 0, 3), (2, 1, 0, 0), (2, 1, 0, 1), (2, 1, 0, 2), (2, 1, 0, 3)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v13, v35, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v17, v36, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v25, v37, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v26, v38, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v27, v39, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v28, v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v29, v41, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v30, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v31, v43, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v32, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v33, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v34, v46, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (3,0,0,0:vw1); (3,0,0,1:vw1); (3,0,0,2:vw1); (3,0,0,3:vw1); (3,1,0,0:vw1); (3,1,0,1:vw1); (3,1,0,2:vw1); (3,1,0,3:vw1); (4,0,0,0:vw1); (4,0,0,1:vw1); (4,0,0,2:vw1); (4,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v16, BufferOOB
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v35, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v35, v16, v35, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v36, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v36, v16, v36, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v37, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v16, v37, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v38, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v38, v16, v38, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v39, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v39, v16, v39, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v40, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v16, v40, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v41, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v41, v16, v41, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v42, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v16, v42, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v43, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v43, v16, v43, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v44, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v16, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v16, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v46, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v16, v46, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc24           // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+9], acc25           // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+17], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+18], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+19], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+20], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+21], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+22], acc31          // copy acc to vreg[31]
v_accvgpr_read_b32 v[vgprValuC+23], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+24], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+25], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+26], acc35          // copy acc to vreg[35]

/* rC *= alpha batchElements=[(3, 0, 0, 0), (3, 0, 0, 1), (3, 0, 0, 2), (3, 0, 0, 3), (3, 1, 0, 0), (3, 1, 0, 1), (3, 1, 0, 2), (3, 1, 0, 3), (4, 0, 0, 0), (4, 0, 0, 1), (4, 0, 0, 2), (4, 0, 0, 3)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v13, v35, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v17, v36, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v25, v37, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v26, v38, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v27, v39, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v28, v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v29, v41, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v30, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v31, v43, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v32, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v33, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v34, v46, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (4,1,0,0:vw1); (4,1,0,1:vw1); (4,1,0,2:vw1); (4,1,0,3:vw1); (5,0,0,0:vw1); (5,0,0,1:vw1); (5,0,0,2:vw1); (5,0,0,3:vw1); (5,1,0,0:vw1); (5,1,0,1:vw1); (5,1,0,2:vw1); (5,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v16, BufferOOB
/* (d1,vc1,d0,vc0)=(4,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v35, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v35, v16, v35, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v36, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v36, v16, v36, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v37, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v37, v16, v37, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v38, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v38, v16, v38, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v39, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v39, v16, v39, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v40, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v16, v40, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v41, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v41, v16, v41, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v42, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v42, v16, v42, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v43, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v43, v16, v43, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v44, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v44, v16, v44, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v16, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v46, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v46, v16, v46, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc36           // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+9], acc37           // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+17], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+18], acc39          // copy acc to vreg[39]
v_accvgpr_read_b32 v[vgprValuC+19], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+20], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+21], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+22], acc43          // copy acc to vreg[43]
v_accvgpr_read_b32 v[vgprValuC+23], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+24], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+25], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+26], acc47          // copy acc to vreg[47]

/* rC *= alpha batchElements=[(4, 1, 0, 0), (4, 1, 0, 1), (4, 1, 0, 2), (4, 1, 0, 3), (5, 0, 0, 0), (5, 0, 0, 1), (5, 0, 0, 2), (5, 0, 0, 3), (5, 1, 0, 0), (5, 1, 0, 1), (5, 1, 0, 2), (5, 1, 0, 3)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v13, v35, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v17, v36, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v25, v37, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v26, v38, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v27, v39, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v28, v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v29, v41, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v30, v42, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v31, v43, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v32, v44, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v33, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dword v34, v46, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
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
label_GW_B0_FD0_VW4_Then_Deferred_2:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=12 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (2,0,0,0:vw4); (2,1,0,0:vw4); (3,0,0,0:vw4); (3,1,0,0:vw4); (4,0,0,0:vw4); (4,1,0,0:vw4); (5,0,0,0:vw4); (5,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v16, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v13, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v13, v16, v13, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v17, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v17, v16, v17, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v25, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v25, v16, v25, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v26, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v16, v26, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v27, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v16, v27, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v76, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v76, v16, v76, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v77, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v77, v16, v77, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v78, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v78, v16, v78, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v79, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v79, v16, v79, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v80, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v80, v16, v80, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v81, v12, v9, 2                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v81, v16, v81, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v82, v12, v14, 2                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v82, v16, v82, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+28], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+29], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+30], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+31], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+32], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+33], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+34], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+35], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+36], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+37], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+38], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+39], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+40], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+41], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+42], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+43], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+44], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+45], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+46], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+47], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+48], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+49], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+50], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+51], acc31          // copy acc to vreg[31]
v_accvgpr_read_b32 v[vgprValuC+52], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+53], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+54], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+55], acc35          // copy acc to vreg[35]
v_accvgpr_read_b32 v[vgprValuC+56], acc36          // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+57], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+58], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+59], acc39          // copy acc to vreg[39]
v_accvgpr_read_b32 v[vgprValuC+60], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+61], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+62], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+63], acc43          // copy acc to vreg[43]
v_accvgpr_read_b32 v[vgprValuC+64], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+65], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+66], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+67], acc47          // copy acc to vreg[47]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (2, 0, 0, 0), (2, 1, 0, 0), (3, 0, 0, 0), (3, 1, 0, 0), (4, 0, 0, 0), (4, 1, 0, 0), (5, 0, 0, 0), (5, 1, 0, 0)] */

/* apply mask, calc new C and issue writes */
buffer_store_dwordx4 v[28:31], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[32:35], v17, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[36:39], v25, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[40:43], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[44:47], v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[48:51], v76, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[52:55], v77, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[56:59], v78, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[60:63], v79, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[64:67], v80, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[68:71], v81, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[72:75], v82, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW4_Then_Deferred_Return_2, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_1           // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_2
label_DeferredReturnDir_1:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_2
label_GW_B1_FD0_VW1_Then_Deferred:
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_To_Activation_Gelu_VW1_beta_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_To_Activation_Relu_VW1_beta_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_To_Activation_Sigmoid_VW1_beta_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_To_Activation_Silu_VW1_beta_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_To_Activation_Clamp_VW1_beta_1 // Branch if true
label_To_Activation_None_VW1_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_None_VW1, 4        // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_2
label_To_Activation_Gelu_VW1_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Gelu_VW1, 4        // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_2
label_To_Activation_Relu_VW1_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Relu_VW1, 4        // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_2
label_To_Activation_Sigmoid_VW1_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Sigmoid_VW1, 4     // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_2
label_To_Activation_Silu_VW1_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Silu_VW1, 4        // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_2
label_To_Activation_Clamp_VW1_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Clamp_VW1, 4       // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_2
label_ActivationSetPCAddrEnd_2:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=12 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1); (0,0,0,2:vw1); (0,0,0,3:vw1); (0,1,0,0:vw1); (0,1,0,1:vw1); (0,1,0,2:vw1); (0,1,0,3:vw1); (1,0,0,0:vw1); (1,0,0,1:vw1); (1,0,0,2:vw1); (1,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v18, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v40, v11, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v18, v40, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v37, v40, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v41, v9, s72
v_lshlrev_b32 v41, 0x2, v41                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v38, v41 offset:0                      // load Bias
ds_read_b32 v39, v41 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v40, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v18, v40, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v18, v45, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v42, v45, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v46, v14, s72
v_lshlrev_b32 v46, 0x2, v46                        // Bias address scaled by BPE
ds_read_b32 v43, v46 offset:0                      // load Bias
ds_read_b32 v44, v46 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v45, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v18, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v50, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v18, v50, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v47, v50, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v51, v14, s72
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v50, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v18, v50, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v55, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v52, v55, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v56, v14, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v55, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v60, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v18, v60, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v57, v60, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v61, v14, s72
v_lshlrev_b32 v61, 0x2, v61                        // Bias address scaled by BPE
ds_read_b32 v58, v61 offset:0                      // load Bias
ds_read_b32 v59, v61 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v60, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v18, v60, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v65, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v65, v18, v65, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v62, v65, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v66, v14, s72
v_lshlrev_b32 v66, 0x2, v66                        // Bias address scaled by BPE
ds_read_b32 v63, v66 offset:0                      // load Bias
ds_read_b32 v64, v66 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v65, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v65, v18, v65, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v70, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v18, v70, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v67, v70, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v71, v14, s72
v_lshlrev_b32 v71, 0x2, v71                        // Bias address scaled by BPE
ds_read_b32 v68, v71 offset:0                      // load Bias
ds_read_b32 v69, v71 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v70, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v18, v70, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v75, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v72, v75, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v76, v14, s72
v_lshlrev_b32 v76, 0x2, v76                        // Bias address scaled by BPE
ds_read_b32 v73, v76 offset:0                      // load Bias
ds_read_b32 v74, v76 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v75, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v78, v11, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v78, v18, v78, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v77, v78, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v79, v9, s72
v_lshlrev_b32 v79, 0x2, v79                        // Bias address scaled by BPE
v_add_lshl_u32 v78, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v78, v18, v78, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v81, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v81, v18, v81, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v80, v81, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v82, v14, s72
v_lshlrev_b32 v82, 0x2, v82                        // Bias address scaled by BPE
v_add_lshl_u32 v81, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v81, v18, v81, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v84, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v84, v18, v84, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v83, v84, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v85, v14, s72
v_lshlrev_b32 v85, 0x2, v85                        // Bias address scaled by BPE
v_add_lshl_u32 v84, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v84, v18, v84, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v87, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v87, v18, v87, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v86, v87, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v88, v14, s72
v_lshlrev_b32 v88, 0x2, v88                        // Bias address scaled by BPE
v_add_lshl_u32 v87, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v87, v18, v87, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+11], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+19], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+20], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+21], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+22], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+23], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+24], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+25], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+26], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+27], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+28], acc11          // copy acc to vreg[11]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3), (0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, 2), (0, 1, 0, 3), (1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+11], s[sgprAlpha], v[vgprValuC+11] // *= alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+19] // *= alpha
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_mul_f32 v[vgprValuC+28], s[sgprAlpha], v[vgprValuC+28] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v39, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v37 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+5], v14, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v14, v38, v[vgprValuC+5]                 // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v13, v14
v_cvt_pk_bf16_f32 v13, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v13, v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+11], v44, v[vgprValuC+11]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v42 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+11], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v43, v[vgprValuC+11]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v19, v14
v_cvt_pk_bf16_f32 v19, v[vgprValuC+11], v[vgprValuC+11] // convert C to bf16 in gwvw==1
buffer_store_short v19, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v49, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v47 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v48, v[vgprValuC+19]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v27, v14
v_cvt_pk_bf16_f32 v27, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v27, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+20], v54, v[vgprValuC+20]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v52 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v53, v[vgprValuC+20]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v28, v14
v_cvt_pk_bf16_f32 v28, v[vgprValuC+20], v[vgprValuC+20] // convert C to bf16 in gwvw==1
buffer_store_short v28, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+21], v59, v[vgprValuC+21]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v57 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v58, v[vgprValuC+21]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v29, v14
v_cvt_pk_bf16_f32 v29, v[vgprValuC+21], v[vgprValuC+21] // convert C to bf16 in gwvw==1
buffer_store_short v29, v60, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+22], v64, v[vgprValuC+22]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v62 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v63, v[vgprValuC+22]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v30, v14
v_cvt_pk_bf16_f32 v30, v[vgprValuC+22], v[vgprValuC+22] // convert C to bf16 in gwvw==1
buffer_store_short v30, v65, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+23], v69, v[vgprValuC+23]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v67 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v68, v[vgprValuC+23]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v31, v14
v_cvt_pk_bf16_f32 v31, v[vgprValuC+23], v[vgprValuC+23] // convert C to bf16 in gwvw==1
buffer_store_short v31, v70, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+24], v74, v[vgprValuC+24]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v72 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v73, v[vgprValuC+24]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v32, v14
v_cvt_pk_bf16_f32 v32, v[vgprValuC+24], v[vgprValuC+24] // convert C to bf16 in gwvw==1
buffer_store_short v32, v75, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+25], v39, v[vgprValuC+25]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v77 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v38, v[vgprValuC+25]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v33, v14
v_cvt_pk_bf16_f32 v33, v[vgprValuC+25], v[vgprValuC+25] // convert C to bf16 in gwvw==1
buffer_store_short v33, v78, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+26], v44, v[vgprValuC+26]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v80 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v43, v[vgprValuC+26]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v34, v14
v_cvt_pk_bf16_f32 v34, v[vgprValuC+26], v[vgprValuC+26] // convert C to bf16 in gwvw==1
buffer_store_short v34, v81, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+27], v49, v[vgprValuC+27]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v83 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v48, v[vgprValuC+27]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v35, v14
v_cvt_pk_bf16_f32 v35, v[vgprValuC+27], v[vgprValuC+27] // convert C to bf16 in gwvw==1
buffer_store_short v35, v84, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+28], v54, v[vgprValuC+28]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v86 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+28], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v53, v[vgprValuC+28]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v36, v14
v_cvt_pk_bf16_f32 v36, v[vgprValuC+28], v[vgprValuC+28] // convert C to bf16 in gwvw==1
buffer_store_short v36, v87, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (1,1,0,0:vw1); (1,1,0,1:vw1); (1,1,0,2:vw1); (1,1,0,3:vw1); (2,0,0,0:vw1); (2,0,0,1:vw1); (2,0,0,2:vw1); (2,0,0,3:vw1); (2,1,0,0:vw1); (2,1,0,1:vw1); (2,1,0,2:vw1); (2,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v18, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v40, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v18, v40, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v37, v40, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v41, v14, s72
v_lshlrev_b32 v41, 0x2, v41                        // Bias address scaled by BPE
ds_read_b32 v38, v41 offset:0                      // load Bias
ds_read_b32 v39, v41 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v40, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v18, v40, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v18, v45, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v42, v45, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v46, v14, s72
v_lshlrev_b32 v46, 0x2, v46                        // Bias address scaled by BPE
ds_read_b32 v43, v46 offset:0                      // load Bias
ds_read_b32 v44, v46 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v45, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v18, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v50, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v18, v50, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v47, v50, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v51, v14, s72
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v50, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v18, v50, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v55, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v52, v55, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v56, v14, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v55, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v60, v11, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v18, v60, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v57, v60, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v61, v9, s72
v_lshlrev_b32 v61, 0x2, v61                        // Bias address scaled by BPE
ds_read_b32 v58, v61 offset:0                      // load Bias
ds_read_b32 v59, v61 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v60, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v18, v60, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v65, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v65, v18, v65, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v62, v65, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v66, v14, s72
v_lshlrev_b32 v66, 0x2, v66                        // Bias address scaled by BPE
ds_read_b32 v63, v66 offset:0                      // load Bias
ds_read_b32 v64, v66 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v65, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v65, v18, v65, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v70, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v18, v70, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v67, v70, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v71, v14, s72
v_lshlrev_b32 v71, 0x2, v71                        // Bias address scaled by BPE
ds_read_b32 v68, v71 offset:0                      // load Bias
ds_read_b32 v69, v71 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v70, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v18, v70, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v75, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v72, v75, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v76, v14, s72
v_lshlrev_b32 v76, 0x2, v76                        // Bias address scaled by BPE
ds_read_b32 v73, v76 offset:0                      // load Bias
ds_read_b32 v74, v76 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v75, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v78, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v78, v18, v78, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v77, v78, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v79, v14, s72
v_lshlrev_b32 v79, 0x2, v79                        // Bias address scaled by BPE
v_add_lshl_u32 v78, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v78, v18, v78, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v81, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v81, v18, v81, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v80, v81, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v82, v14, s72
v_lshlrev_b32 v82, 0x2, v82                        // Bias address scaled by BPE
v_add_lshl_u32 v81, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v81, v18, v81, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v84, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v84, v18, v84, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v83, v84, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v85, v14, s72
v_lshlrev_b32 v85, 0x2, v85                        // Bias address scaled by BPE
v_add_lshl_u32 v84, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v84, v18, v84, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v87, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v87, v18, v87, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v86, v87, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v88, v14, s72
v_lshlrev_b32 v88, 0x2, v88                        // Bias address scaled by BPE
v_add_lshl_u32 v87, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v87, v18, v87, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc12           // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+11], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+19], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+20], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+21], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+22], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+23], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+24], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+25], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+26], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+27], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+28], acc23          // copy acc to vreg[23]

/* rC *= alpha batchElements=[(1, 1, 0, 0), (1, 1, 0, 1), (1, 1, 0, 2), (1, 1, 0, 3), (2, 0, 0, 0), (2, 0, 0, 1), (2, 0, 0, 2), (2, 0, 0, 3), (2, 1, 0, 0), (2, 1, 0, 1), (2, 1, 0, 2), (2, 1, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+11], s[sgprAlpha], v[vgprValuC+11] // *= alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+19] // *= alpha
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_mul_f32 v[vgprValuC+28], s[sgprAlpha], v[vgprValuC+28] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v39, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v37 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+5], v14, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v14, v38, v[vgprValuC+5]                 // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v13, v14
v_cvt_pk_bf16_f32 v13, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v13, v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+11], v44, v[vgprValuC+11]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v42 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+11], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v43, v[vgprValuC+11]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v19, v14
v_cvt_pk_bf16_f32 v19, v[vgprValuC+11], v[vgprValuC+11] // convert C to bf16 in gwvw==1
buffer_store_short v19, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v49, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v47 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v48, v[vgprValuC+19]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v27, v14
v_cvt_pk_bf16_f32 v27, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v27, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+20], v54, v[vgprValuC+20]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v52 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v53, v[vgprValuC+20]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v28, v14
v_cvt_pk_bf16_f32 v28, v[vgprValuC+20], v[vgprValuC+20] // convert C to bf16 in gwvw==1
buffer_store_short v28, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+21], v59, v[vgprValuC+21]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v57 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v58, v[vgprValuC+21]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v29, v14
v_cvt_pk_bf16_f32 v29, v[vgprValuC+21], v[vgprValuC+21] // convert C to bf16 in gwvw==1
buffer_store_short v29, v60, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+22], v64, v[vgprValuC+22]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v62 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v63, v[vgprValuC+22]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v30, v14
v_cvt_pk_bf16_f32 v30, v[vgprValuC+22], v[vgprValuC+22] // convert C to bf16 in gwvw==1
buffer_store_short v30, v65, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+23], v69, v[vgprValuC+23]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v67 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v68, v[vgprValuC+23]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v31, v14
v_cvt_pk_bf16_f32 v31, v[vgprValuC+23], v[vgprValuC+23] // convert C to bf16 in gwvw==1
buffer_store_short v31, v70, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+24], v74, v[vgprValuC+24]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v72 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v73, v[vgprValuC+24]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v32, v14
v_cvt_pk_bf16_f32 v32, v[vgprValuC+24], v[vgprValuC+24] // convert C to bf16 in gwvw==1
buffer_store_short v32, v75, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+25], v39, v[vgprValuC+25]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v77 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v38, v[vgprValuC+25]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v33, v14
v_cvt_pk_bf16_f32 v33, v[vgprValuC+25], v[vgprValuC+25] // convert C to bf16 in gwvw==1
buffer_store_short v33, v78, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+26], v44, v[vgprValuC+26]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v80 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v43, v[vgprValuC+26]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v34, v14
v_cvt_pk_bf16_f32 v34, v[vgprValuC+26], v[vgprValuC+26] // convert C to bf16 in gwvw==1
buffer_store_short v34, v81, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+27], v49, v[vgprValuC+27]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v83 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v48, v[vgprValuC+27]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v35, v14
v_cvt_pk_bf16_f32 v35, v[vgprValuC+27], v[vgprValuC+27] // convert C to bf16 in gwvw==1
buffer_store_short v35, v84, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+28], v54, v[vgprValuC+28]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v86 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+28], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v53, v[vgprValuC+28]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v36, v14
v_cvt_pk_bf16_f32 v36, v[vgprValuC+28], v[vgprValuC+28] // convert C to bf16 in gwvw==1
buffer_store_short v36, v87, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (3,0,0,0:vw1); (3,0,0,1:vw1); (3,0,0,2:vw1); (3,0,0,3:vw1); (3,1,0,0:vw1); (3,1,0,1:vw1); (3,1,0,2:vw1); (3,1,0,3:vw1); (4,0,0,0:vw1); (4,0,0,1:vw1); (4,0,0,2:vw1); (4,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v18, BufferOOB
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v40, v11, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v18, v40, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v37, v40, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v41, v9, s72
v_lshlrev_b32 v41, 0x2, v41                        // Bias address scaled by BPE
ds_read_b32 v38, v41 offset:0                      // load Bias
ds_read_b32 v39, v41 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v40, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v18, v40, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v18, v45, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v42, v45, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v46, v14, s72
v_lshlrev_b32 v46, 0x2, v46                        // Bias address scaled by BPE
ds_read_b32 v43, v46 offset:0                      // load Bias
ds_read_b32 v44, v46 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v45, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v18, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v50, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v18, v50, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v47, v50, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v51, v14, s72
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v50, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v18, v50, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v55, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v52, v55, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v56, v14, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v55, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v60, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v18, v60, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v57, v60, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v61, v14, s72
v_lshlrev_b32 v61, 0x2, v61                        // Bias address scaled by BPE
ds_read_b32 v58, v61 offset:0                      // load Bias
ds_read_b32 v59, v61 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v60, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v18, v60, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v65, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v65, v18, v65, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v62, v65, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v66, v14, s72
v_lshlrev_b32 v66, 0x2, v66                        // Bias address scaled by BPE
ds_read_b32 v63, v66 offset:0                      // load Bias
ds_read_b32 v64, v66 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v65, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v65, v18, v65, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v70, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v18, v70, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v67, v70, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v71, v14, s72
v_lshlrev_b32 v71, 0x2, v71                        // Bias address scaled by BPE
ds_read_b32 v68, v71 offset:0                      // load Bias
ds_read_b32 v69, v71 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v70, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v18, v70, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v75, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v72, v75, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v76, v14, s72
v_lshlrev_b32 v76, 0x2, v76                        // Bias address scaled by BPE
ds_read_b32 v73, v76 offset:0                      // load Bias
ds_read_b32 v74, v76 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v75, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v78, v11, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v78, v18, v78, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v77, v78, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v79, v9, s72
v_lshlrev_b32 v79, 0x2, v79                        // Bias address scaled by BPE
v_add_lshl_u32 v78, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v78, v18, v78, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v81, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v81, v18, v81, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v80, v81, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v82, v14, s72
v_lshlrev_b32 v82, 0x2, v82                        // Bias address scaled by BPE
v_add_lshl_u32 v81, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v81, v18, v81, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v84, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v84, v18, v84, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v83, v84, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v85, v14, s72
v_lshlrev_b32 v85, 0x2, v85                        // Bias address scaled by BPE
v_add_lshl_u32 v84, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v84, v18, v84, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v87, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v87, v18, v87, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v86, v87, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v88, v14, s72
v_lshlrev_b32 v88, 0x2, v88                        // Bias address scaled by BPE
v_add_lshl_u32 v87, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v87, v18, v87, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc24           // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+11], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+19], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+20], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+21], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+22], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+23], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+24], acc31          // copy acc to vreg[31]
v_accvgpr_read_b32 v[vgprValuC+25], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+26], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+27], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+28], acc35          // copy acc to vreg[35]

/* rC *= alpha batchElements=[(3, 0, 0, 0), (3, 0, 0, 1), (3, 0, 0, 2), (3, 0, 0, 3), (3, 1, 0, 0), (3, 1, 0, 1), (3, 1, 0, 2), (3, 1, 0, 3), (4, 0, 0, 0), (4, 0, 0, 1), (4, 0, 0, 2), (4, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+11], s[sgprAlpha], v[vgprValuC+11] // *= alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+19] // *= alpha
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_mul_f32 v[vgprValuC+28], s[sgprAlpha], v[vgprValuC+28] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v39, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v37 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+5], v14, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v14, v38, v[vgprValuC+5]                 // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v13, v14
v_cvt_pk_bf16_f32 v13, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v13, v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+11], v44, v[vgprValuC+11]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v42 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+11], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v43, v[vgprValuC+11]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v19, v14
v_cvt_pk_bf16_f32 v19, v[vgprValuC+11], v[vgprValuC+11] // convert C to bf16 in gwvw==1
buffer_store_short v19, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v49, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v47 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v48, v[vgprValuC+19]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v27, v14
v_cvt_pk_bf16_f32 v27, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v27, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+20], v54, v[vgprValuC+20]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v52 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v53, v[vgprValuC+20]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v28, v14
v_cvt_pk_bf16_f32 v28, v[vgprValuC+20], v[vgprValuC+20] // convert C to bf16 in gwvw==1
buffer_store_short v28, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+21], v59, v[vgprValuC+21]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v57 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v58, v[vgprValuC+21]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v29, v14
v_cvt_pk_bf16_f32 v29, v[vgprValuC+21], v[vgprValuC+21] // convert C to bf16 in gwvw==1
buffer_store_short v29, v60, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+22], v64, v[vgprValuC+22]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v62 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v63, v[vgprValuC+22]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v30, v14
v_cvt_pk_bf16_f32 v30, v[vgprValuC+22], v[vgprValuC+22] // convert C to bf16 in gwvw==1
buffer_store_short v30, v65, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+23], v69, v[vgprValuC+23]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v67 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v68, v[vgprValuC+23]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v31, v14
v_cvt_pk_bf16_f32 v31, v[vgprValuC+23], v[vgprValuC+23] // convert C to bf16 in gwvw==1
buffer_store_short v31, v70, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+24], v74, v[vgprValuC+24]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v72 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v73, v[vgprValuC+24]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v32, v14
v_cvt_pk_bf16_f32 v32, v[vgprValuC+24], v[vgprValuC+24] // convert C to bf16 in gwvw==1
buffer_store_short v32, v75, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+25], v39, v[vgprValuC+25]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v77 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v38, v[vgprValuC+25]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v33, v14
v_cvt_pk_bf16_f32 v33, v[vgprValuC+25], v[vgprValuC+25] // convert C to bf16 in gwvw==1
buffer_store_short v33, v78, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+26], v44, v[vgprValuC+26]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v80 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v43, v[vgprValuC+26]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v34, v14
v_cvt_pk_bf16_f32 v34, v[vgprValuC+26], v[vgprValuC+26] // convert C to bf16 in gwvw==1
buffer_store_short v34, v81, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+27], v49, v[vgprValuC+27]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v83 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v48, v[vgprValuC+27]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v35, v14
v_cvt_pk_bf16_f32 v35, v[vgprValuC+27], v[vgprValuC+27] // convert C to bf16 in gwvw==1
buffer_store_short v35, v84, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+28], v54, v[vgprValuC+28]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v86 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+28], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v53, v[vgprValuC+28]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v36, v14
v_cvt_pk_bf16_f32 v36, v[vgprValuC+28], v[vgprValuC+28] // convert C to bf16 in gwvw==1
buffer_store_short v36, v87, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (4,1,0,0:vw1); (4,1,0,1:vw1); (4,1,0,2:vw1); (4,1,0,3:vw1); (5,0,0,0:vw1); (5,0,0,1:vw1); (5,0,0,2:vw1); (5,0,0,3:vw1); (5,1,0,0:vw1); (5,1,0,1:vw1); (5,1,0,2:vw1); (5,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v18, BufferOOB
/* (d1,vc1,d0,vc0)=(4,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v40, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v18, v40, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v37, v40, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v41, v14, s72
v_lshlrev_b32 v41, 0x2, v41                        // Bias address scaled by BPE
ds_read_b32 v38, v41 offset:0                      // load Bias
ds_read_b32 v39, v41 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v40, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v18, v40, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v45, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v18, v45, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v42, v45, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v46, v14, s72
v_lshlrev_b32 v46, 0x2, v46                        // Bias address scaled by BPE
ds_read_b32 v43, v46 offset:0                      // load Bias
ds_read_b32 v44, v46 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v45, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v45, v18, v45, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v50, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v18, v50, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v47, v50, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v51, v14, s72
v_lshlrev_b32 v51, 0x2, v51                        // Bias address scaled by BPE
ds_read_b32 v48, v51 offset:0                      // load Bias
ds_read_b32 v49, v51 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v50, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v50, v18, v50, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v55, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v52, v55, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v56, v14, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v55, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v60, v11, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v18, v60, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v57, v60, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v61, v9, s72
v_lshlrev_b32 v61, 0x2, v61                        // Bias address scaled by BPE
ds_read_b32 v58, v61 offset:0                      // load Bias
ds_read_b32 v59, v61 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v60, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v60, v18, v60, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v65, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v65, v18, v65, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v62, v65, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v66, v14, s72
v_lshlrev_b32 v66, 0x2, v66                        // Bias address scaled by BPE
ds_read_b32 v63, v66 offset:0                      // load Bias
ds_read_b32 v64, v66 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v65, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v65, v18, v65, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v70, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v18, v70, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v67, v70, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v71, v14, s72
v_lshlrev_b32 v71, 0x2, v71                        // Bias address scaled by BPE
ds_read_b32 v68, v71 offset:0                      // load Bias
ds_read_b32 v69, v71 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v70, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v70, v18, v70, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v75, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v72, v75, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v76, v14, s72
v_lshlrev_b32 v76, 0x2, v76                        // Bias address scaled by BPE
ds_read_b32 v73, v76 offset:0                      // load Bias
ds_read_b32 v74, v76 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v75, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v78, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v78, v18, v78, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v77, v78, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v79, v14, s72
v_lshlrev_b32 v79, 0x2, v79                        // Bias address scaled by BPE
v_add_lshl_u32 v78, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v78, v18, v78, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v81, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v81, v18, v81, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v80, v81, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v82, v14, s72
v_lshlrev_b32 v82, 0x2, v82                        // Bias address scaled by BPE
v_add_lshl_u32 v81, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v81, v18, v81, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v84, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v84, v18, v84, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v83, v84, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v85, v14, s72
v_lshlrev_b32 v85, 0x2, v85                        // Bias address scaled by BPE
v_add_lshl_u32 v84, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v84, v18, v84, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v87, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v87, v18, v87, s[76:77]              // LDC clip if OOB. offset
buffer_load_short_d16 v86, v87, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v88, v14, s72
v_lshlrev_b32 v88, 0x2, v88                        // Bias address scaled by BPE
v_add_lshl_u32 v87, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v87, v18, v87, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc36           // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+11], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+19], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+20], acc39          // copy acc to vreg[39]
v_accvgpr_read_b32 v[vgprValuC+21], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+22], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+23], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+24], acc43          // copy acc to vreg[43]
v_accvgpr_read_b32 v[vgprValuC+25], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+26], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+27], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+28], acc47          // copy acc to vreg[47]

/* rC *= alpha batchElements=[(4, 1, 0, 0), (4, 1, 0, 1), (4, 1, 0, 2), (4, 1, 0, 3), (5, 0, 0, 0), (5, 0, 0, 1), (5, 0, 0, 2), (5, 0, 0, 3), (5, 1, 0, 0), (5, 1, 0, 1), (5, 1, 0, 2), (5, 1, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+11], s[sgprAlpha], v[vgprValuC+11] // *= alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+19] // *= alpha
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_mul_f32 v[vgprValuC+28], s[sgprAlpha], v[vgprValuC+28] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v39, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v37 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+5], v14, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v14, v38, v[vgprValuC+5]                 // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v13, v14
v_cvt_pk_bf16_f32 v13, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v13, v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+11], v44, v[vgprValuC+11]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v42 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+11], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v43, v[vgprValuC+11]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v19, v14
v_cvt_pk_bf16_f32 v19, v[vgprValuC+11], v[vgprValuC+11] // convert C to bf16 in gwvw==1
buffer_store_short v19, v45, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v49, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v47 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v48, v[vgprValuC+19]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v27, v14
v_cvt_pk_bf16_f32 v27, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v27, v50, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+20], v54, v[vgprValuC+20]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v52 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v53, v[vgprValuC+20]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v28, v14
v_cvt_pk_bf16_f32 v28, v[vgprValuC+20], v[vgprValuC+20] // convert C to bf16 in gwvw==1
buffer_store_short v28, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+21], v59, v[vgprValuC+21]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v57 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v58, v[vgprValuC+21]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v29, v14
v_cvt_pk_bf16_f32 v29, v[vgprValuC+21], v[vgprValuC+21] // convert C to bf16 in gwvw==1
buffer_store_short v29, v60, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+22], v64, v[vgprValuC+22]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v62 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v63, v[vgprValuC+22]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v30, v14
v_cvt_pk_bf16_f32 v30, v[vgprValuC+22], v[vgprValuC+22] // convert C to bf16 in gwvw==1
buffer_store_short v30, v65, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+23], v69, v[vgprValuC+23]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v67 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v68, v[vgprValuC+23]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v31, v14
v_cvt_pk_bf16_f32 v31, v[vgprValuC+23], v[vgprValuC+23] // convert C to bf16 in gwvw==1
buffer_store_short v31, v70, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+24], v74, v[vgprValuC+24]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v72 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v73, v[vgprValuC+24]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v32, v14
v_cvt_pk_bf16_f32 v32, v[vgprValuC+24], v[vgprValuC+24] // convert C to bf16 in gwvw==1
buffer_store_short v32, v75, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+25], v39, v[vgprValuC+25]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v77 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v38, v[vgprValuC+25]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v33, v14
v_cvt_pk_bf16_f32 v33, v[vgprValuC+25], v[vgprValuC+25] // convert C to bf16 in gwvw==1
buffer_store_short v33, v78, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+26], v44, v[vgprValuC+26]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v80 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v43, v[vgprValuC+26]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v34, v14
v_cvt_pk_bf16_f32 v34, v[vgprValuC+26], v[vgprValuC+26] // convert C to bf16 in gwvw==1
buffer_store_short v34, v81, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+27], v49, v[vgprValuC+27]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v83 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v48, v[vgprValuC+27]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v35, v14
v_cvt_pk_bf16_f32 v35, v[vgprValuC+27], v[vgprValuC+27] // convert C to bf16 in gwvw==1
buffer_store_short v35, v84, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+28], v54, v[vgprValuC+28]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v14, v86 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+28], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_add_f32 v14, v53, v[vgprValuC+28]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v36, v14
v_cvt_pk_bf16_f32 v36, v[vgprValuC+28], v[vgprValuC+28] // convert C to bf16 in gwvw==1
buffer_store_short v36, v87, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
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
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_To_Activation_Gelu_VW4_2_beta_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_To_Activation_Relu_VW4_2_beta_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_To_Activation_Sigmoid_VW4_2_beta_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_To_Activation_Silu_VW4_2_beta_1 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_To_Activation_Clamp_VW4_2_beta_1 // Branch if true
label_To_Activation_None_VW4_2_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_None_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_3
label_To_Activation_Gelu_VW4_2_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Gelu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_3
label_To_Activation_Relu_VW4_2_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Relu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_3
label_To_Activation_Sigmoid_VW4_2_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Sigmoid_VW4_2, 4   // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_3
label_To_Activation_Silu_VW4_2_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Silu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_3
label_To_Activation_Clamp_VW4_2_beta_1:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Clamp_VW4_2, 4     // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_3
label_ActivationSetPCAddrEnd_3:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=12 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (2,0,0,0:vw4); (2,1,0,0:vw4); (3,0,0,0:vw4); (3,1,0,0:vw4); (4,0,0,0:vw4); (4,1,0,0:vw4); (5,0,0,0:vw4); (5,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v18, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v13, v11, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v13, v18, v13, s[76:77]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[76:77], v13, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v19, v9, s72
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[80:83], v19 offset:0                // load Bias
ds_read_b128 v[84:87], v19 offset:1024             // load scaleAlpha
v_add_lshl_u32 v13, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v13, v18, v13, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v27, v11, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v18, v27, s[76:77]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[78:79], v27, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v96, v14, s72
v_lshlrev_b32 v96, 0x2, v96                        // Bias address scaled by BPE
ds_read_b128 v[88:91], v96 offset:0                // load Bias
ds_read_b128 v[92:95], v96 offset:1024             // load scaleAlpha
v_add_lshl_u32 v27, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v18, v27, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v97, v11, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v97, v18, v97, s[76:77]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[98:99], v97, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v100, v9, s72
v_lshlrev_b32 v100, 0x2, v100                      // Bias address scaled by BPE
v_add_lshl_u32 v97, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v97, v18, v97, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v101, v11, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v101, v18, v101, s[76:77]            // LDC clip if OOB. offset
buffer_load_dwordx2 v[102:103], v101, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v104, v14, s72
v_lshlrev_b32 v104, 0x2, v104                      // Bias address scaled by BPE
v_add_lshl_u32 v101, v12, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v101, v18, v101, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v105, v11, v9, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v105, v18, v105, s[76:77]            // LDC clip if OOB. offset
buffer_load_dwordx2 v[106:107], v105, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v108, v9, s72
v_lshlrev_b32 v108, 0x2, v108                      // Bias address scaled by BPE
v_add_lshl_u32 v105, v12, v9, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v105, v18, v105, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v109, v11, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v109, v18, v109, s[76:77]            // LDC clip if OOB. offset
buffer_load_dwordx2 v[110:111], v109, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v112, v14, s72
v_lshlrev_b32 v112, 0x2, v112                      // Bias address scaled by BPE
v_add_lshl_u32 v109, v12, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v109, v18, v109, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v113, v11, v9, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v113, v18, v113, s[76:77]            // LDC clip if OOB. offset
buffer_load_dwordx2 v[114:115], v113, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v116, v9, s72
v_lshlrev_b32 v116, 0x2, v116                      // Bias address scaled by BPE
v_add_lshl_u32 v113, v12, v9, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v113, v18, v113, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v117, v11, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v117, v18, v117, s[76:77]            // LDC clip if OOB. offset
buffer_load_dwordx2 v[118:119], v117, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v120, v14, s72
v_lshlrev_b32 v120, 0x2, v120                      // Bias address scaled by BPE
v_add_lshl_u32 v117, v12, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v117, v18, v117, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v121, v11, v9, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v121, v18, v121, s[76:77]            // LDC clip if OOB. offset
buffer_load_dwordx2 v[122:123], v121, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v124, v9, s72
v_lshlrev_b32 v124, 0x2, v124                      // Bias address scaled by BPE
v_add_lshl_u32 v121, v12, v9, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v121, v18, v121, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v125, v11, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v125, v18, v125, s[76:77]            // LDC clip if OOB. offset
buffer_load_dwordx2 v[126:127], v125, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v128, v14, s72
v_lshlrev_b32 v128, 0x2, v128                      // Bias address scaled by BPE
v_add_lshl_u32 v125, v12, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v125, v18, v125, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v129, v11, v9, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v129, v18, v129, s[76:77]            // LDC clip if OOB. offset
buffer_load_dwordx2 v[130:131], v129, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v132, v9, s72
v_lshlrev_b32 v132, 0x2, v132                      // Bias address scaled by BPE
v_add_lshl_u32 v129, v12, v9, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v129, v18, v129, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
v_add_lshl_u32 v133, v11, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v133, v18, v133, s[76:77]            // LDC clip if OOB. offset
buffer_load_dwordx2 v[134:135], v133, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v136, v14, s72
v_lshlrev_b32 v136, 0x2, v136                      // Bias address scaled by BPE
v_add_lshl_u32 v133, v12, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v133, v18, v133, s[76:77]            // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+28], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+29], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+30], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+31], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+32], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+33], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+34], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+35], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+36], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+37], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+38], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+39], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+40], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+41], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+42], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+43], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+44], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+45], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+46], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+47], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+48], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+49], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+50], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+51], acc31          // copy acc to vreg[31]
v_accvgpr_read_b32 v[vgprValuC+52], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+53], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+54], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+55], acc35          // copy acc to vreg[35]
v_accvgpr_read_b32 v[vgprValuC+56], acc36          // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+57], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+58], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+59], acc39          // copy acc to vreg[39]
v_accvgpr_read_b32 v[vgprValuC+60], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+61], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+62], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+63], acc43          // copy acc to vreg[43]
v_accvgpr_read_b32 v[vgprValuC+64], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+65], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+66], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+67], acc47          // copy acc to vreg[47]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (2, 0, 0, 0), (2, 1, 0, 0), (3, 0, 0, 0), (3, 1, 0, 0), (4, 0, 0, 0), (4, 1, 0, 0), (5, 0, 0, 0), (5, 1, 0, 0)] */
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
v_pk_mul_f32 v[vgprValuC+48:vgprValuC+48+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+48:vgprValuC+48+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+50:vgprValuC+50+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+50:vgprValuC+50+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+52:vgprValuC+52+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+52:vgprValuC+52+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+54:vgprValuC+54+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+54:vgprValuC+54+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+56:vgprValuC+56+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+56:vgprValuC+56+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+58:vgprValuC+58+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+58:vgprValuC+58+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+60:vgprValuC+60+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+60:vgprValuC+60+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+62:vgprValuC+62+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+62:vgprValuC+62+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+64:vgprValuC+64+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+64:vgprValuC+64+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+66:vgprValuC+66+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+66:vgprValuC+66+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[84:85], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[86:87], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v76 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v76 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v77 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v77 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+22:vgprValuC+22+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[28:29], v[14:15]
v_mov_b64 v[30:31], v[16:17]
v_cvt_pk_bf16_f32 v28, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v29, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[28:29], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[92:93], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[94:95], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v78 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v78 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v79 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v79 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+26:vgprValuC+26+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[32:33], v[14:15]
v_mov_b64 v[34:35], v[16:17]
v_cvt_pk_bf16_f32 v32, v[vgprValuC+24], v[vgprValuC+25] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v33, v[vgprValuC+26], v[vgprValuC+27] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[32:33], v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], v[84:85], v[vgprValuC+28:vgprValuC+28+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], v[86:87], v[vgprValuC+30:vgprValuC+30+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v98 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+28], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v98 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+29], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v99 src0_sel:WORD_0            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+30], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v99 src0_sel:WORD_1            // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+31], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+30:vgprValuC+30+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[36:37], v[14:15]
v_mov_b64 v[38:39], v[16:17]
v_cvt_pk_bf16_f32 v36, v[vgprValuC+28], v[vgprValuC+29] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v37, v[vgprValuC+30], v[vgprValuC+31] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[36:37], v97, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+32:vgprValuC+32+1], v[92:93], v[vgprValuC+32:vgprValuC+32+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+34:vgprValuC+34+1], v[94:95], v[vgprValuC+34:vgprValuC+34+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v102 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+32], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v102 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+33], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v103 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+34], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v103 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+35], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+32:vgprValuC+32+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+34:vgprValuC+34+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[40:41], v[14:15]
v_mov_b64 v[42:43], v[16:17]
v_cvt_pk_bf16_f32 v40, v[vgprValuC+32], v[vgprValuC+33] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v41, v[vgprValuC+34], v[vgprValuC+35] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[40:41], v101, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+36:vgprValuC+36+1], v[84:85], v[vgprValuC+36:vgprValuC+36+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+38:vgprValuC+38+1], v[86:87], v[vgprValuC+38:vgprValuC+38+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v106 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+36], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v106 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+37], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v107 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+38], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v107 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+39], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+36:vgprValuC+36+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+38:vgprValuC+38+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[44:45], v[14:15]
v_mov_b64 v[46:47], v[16:17]
v_cvt_pk_bf16_f32 v44, v[vgprValuC+36], v[vgprValuC+37] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v45, v[vgprValuC+38], v[vgprValuC+39] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[44:45], v105, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+40:vgprValuC+40+1], v[92:93], v[vgprValuC+40:vgprValuC+40+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+42:vgprValuC+42+1], v[94:95], v[vgprValuC+42:vgprValuC+42+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v110 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+40], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v110 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+41], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v111 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+42], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v111 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+43], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+40:vgprValuC+40+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+42:vgprValuC+42+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[48:49], v[14:15]
v_mov_b64 v[50:51], v[16:17]
v_cvt_pk_bf16_f32 v48, v[vgprValuC+40], v[vgprValuC+41] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v49, v[vgprValuC+42], v[vgprValuC+43] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[48:49], v109, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+44:vgprValuC+44+1], v[84:85], v[vgprValuC+44:vgprValuC+44+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+46:vgprValuC+46+1], v[86:87], v[vgprValuC+46:vgprValuC+46+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v114 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+44], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v114 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+45], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v115 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+46], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v115 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+47], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+44:vgprValuC+44+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+46:vgprValuC+46+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[52:53], v[14:15]
v_mov_b64 v[54:55], v[16:17]
v_cvt_pk_bf16_f32 v52, v[vgprValuC+44], v[vgprValuC+45] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v53, v[vgprValuC+46], v[vgprValuC+47] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[52:53], v113, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+48:vgprValuC+48+1], v[92:93], v[vgprValuC+48:vgprValuC+48+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+50:vgprValuC+50+1], v[94:95], v[vgprValuC+50:vgprValuC+50+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v118 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+48], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v118 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+49], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v119 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+50], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v119 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+51], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+48:vgprValuC+48+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+50:vgprValuC+50+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[56:57], v[14:15]
v_mov_b64 v[58:59], v[16:17]
v_cvt_pk_bf16_f32 v56, v[vgprValuC+48], v[vgprValuC+49] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v57, v[vgprValuC+50], v[vgprValuC+51] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[56:57], v117, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+52:vgprValuC+52+1], v[84:85], v[vgprValuC+52:vgprValuC+52+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+54:vgprValuC+54+1], v[86:87], v[vgprValuC+54:vgprValuC+54+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v122 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+52], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v122 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+53], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v123 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+54], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v123 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+55], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+52:vgprValuC+52+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+54:vgprValuC+54+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[60:61], v[14:15]
v_mov_b64 v[62:63], v[16:17]
v_cvt_pk_bf16_f32 v60, v[vgprValuC+52], v[vgprValuC+53] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v61, v[vgprValuC+54], v[vgprValuC+55] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[60:61], v121, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+56:vgprValuC+56+1], v[92:93], v[vgprValuC+56:vgprValuC+56+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+58:vgprValuC+58+1], v[94:95], v[vgprValuC+58:vgprValuC+58+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v126 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+56], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v126 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+57], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v127 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+58], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v127 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+59], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+56:vgprValuC+56+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+58:vgprValuC+58+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[64:65], v[14:15]
v_mov_b64 v[66:67], v[16:17]
v_cvt_pk_bf16_f32 v64, v[vgprValuC+56], v[vgprValuC+57] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v65, v[vgprValuC+58], v[vgprValuC+59] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[64:65], v125, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+60:vgprValuC+60+1], v[84:85], v[vgprValuC+60:vgprValuC+60+1] // *= ScaleAlphaVecVMulPK(84)(0)
v_pk_mul_f32 v[vgprValuC+62:vgprValuC+62+1], v[86:87], v[vgprValuC+62:vgprValuC+62+1] // *= ScaleAlphaVecVMulPK(84)(2)
v_cvt_f32_bf16 v14, v130 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+60], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v130 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+61], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v131 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+62], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v131 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+63], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[80:81], v[vgprValuC+60:vgprValuC+60+1] // C += bias
v_pk_add_f32 v[16:17], v[82:83], v[vgprValuC+62:vgprValuC+62+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[68:69], v[14:15]
v_mov_b64 v[70:71], v[16:17]
v_cvt_pk_bf16_f32 v68, v[vgprValuC+60], v[vgprValuC+61] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v69, v[vgprValuC+62], v[vgprValuC+63] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[68:69], v129, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+64:vgprValuC+64+1], v[92:93], v[vgprValuC+64:vgprValuC+64+1] // *= ScaleAlphaVecVMulPK(92)(0)
v_pk_mul_f32 v[vgprValuC+66:vgprValuC+66+1], v[94:95], v[vgprValuC+66:vgprValuC+66+1] // *= ScaleAlphaVecVMulPK(92)(2)
v_cvt_f32_bf16 v14, v134 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+64], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v134 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+65], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v135 src0_sel:WORD_0           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+66], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v14, v135 src0_sel:WORD_1           // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+67], v14, s[sgprBeta]       // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[14:15], v[88:89], v[vgprValuC+64:vgprValuC+64+1] // C += bias
v_pk_add_f32 v[16:17], v[90:91], v[vgprValuC+66:vgprValuC+66+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[72:73], v[14:15]
v_mov_b64 v[74:75], v[16:17]
v_cvt_pk_bf16_f32 v72, v[vgprValuC+64], v[vgprValuC+65] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v73, v[vgprValuC+66], v[vgprValuC+67] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[72:73], v133, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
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
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_To_Activation_Gelu_VW1_beta_0 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_To_Activation_Relu_VW1_beta_0 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_To_Activation_Sigmoid_VW1_beta_0 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_To_Activation_Silu_VW1_beta_0 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_To_Activation_Clamp_VW1_beta_0 // Branch if true
label_To_Activation_None_VW1_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_None_VW1, 4        // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_5
label_To_Activation_Gelu_VW1_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Gelu_VW1, 4        // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_5
label_To_Activation_Relu_VW1_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Relu_VW1, 4        // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_5
label_To_Activation_Sigmoid_VW1_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Sigmoid_VW1, 4     // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_5
label_To_Activation_Silu_VW1_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Silu_VW1, 4        // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_5
label_To_Activation_Clamp_VW1_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Clamp_VW1, 4       // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_5
label_ActivationSetPCAddrEnd_5:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=12 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1); (0,0,0,2:vw1); (0,0,0,3:vw1); (0,1,0,0:vw1); (0,1,0,1:vw1); (0,1,0,2:vw1); (0,1,0,3:vw1); (1,0,0,0:vw1); (1,0,0,1:vw1); (1,0,0,2:vw1); (1,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v18, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v40, v9, s72
v_lshlrev_b32 v40, 0x2, v40                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v37, v40 offset:0                      // load Bias
ds_read_b32 v38, v40 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v39, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v39, v18, v39, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v44, v14, s72
v_lshlrev_b32 v44, 0x2, v44                        // Bias address scaled by BPE
ds_read_b32 v41, v44 offset:0                      // load Bias
ds_read_b32 v42, v44 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v43, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v43, v18, v43, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v48, v14, s72
v_lshlrev_b32 v48, 0x2, v48                        // Bias address scaled by BPE
ds_read_b32 v45, v48 offset:0                      // load Bias
ds_read_b32 v46, v48 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v47, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v18, v47, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v52, v14, s72
v_lshlrev_b32 v52, 0x2, v52                        // Bias address scaled by BPE
ds_read_b32 v49, v52 offset:0                      // load Bias
ds_read_b32 v50, v52 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v51, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v51, v18, v51, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v56, v14, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v55, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v60, v14, s72
v_lshlrev_b32 v60, 0x2, v60                        // Bias address scaled by BPE
ds_read_b32 v57, v60 offset:0                      // load Bias
ds_read_b32 v58, v60 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v59, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v59, v18, v59, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v64, v14, s72
v_lshlrev_b32 v64, 0x2, v64                        // Bias address scaled by BPE
ds_read_b32 v61, v64 offset:0                      // load Bias
ds_read_b32 v62, v64 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v63, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v63, v18, v63, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v68, v14, s72
v_lshlrev_b32 v68, 0x2, v68                        // Bias address scaled by BPE
ds_read_b32 v65, v68 offset:0                      // load Bias
ds_read_b32 v66, v68 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v67, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v67, v18, v67, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v70, v9, s72
v_lshlrev_b32 v70, 0x2, v70                        // Bias address scaled by BPE
v_add_lshl_u32 v69, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v69, v18, v69, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v72, v14, s72
v_lshlrev_b32 v72, 0x2, v72                        // Bias address scaled by BPE
v_add_lshl_u32 v71, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v71, v18, v71, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v74, v14, s72
v_lshlrev_b32 v74, 0x2, v74                        // Bias address scaled by BPE
v_add_lshl_u32 v73, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v73, v18, v73, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v76, v14, s72
v_lshlrev_b32 v76, 0x2, v76                        // Bias address scaled by BPE
v_add_lshl_u32 v75, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+11], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+19], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+20], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+21], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+22], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+23], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+24], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+25], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+26], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+27], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+28], acc11          // copy acc to vreg[11]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 3), (0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, 2), (0, 1, 0, 3), (1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+11], s[sgprAlpha], v[vgprValuC+11] // *= alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+19] // *= alpha
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_mul_f32 v[vgprValuC+28], s[sgprAlpha], v[vgprValuC+28] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v38, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_add_f32 v14, v37, v[vgprValuC+5]                 // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v13, v14
v_cvt_pk_bf16_f32 v13, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v13, v39, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+11], v42, v[vgprValuC+11]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v41, v[vgprValuC+11]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v19, v14
v_cvt_pk_bf16_f32 v19, v[vgprValuC+11], v[vgprValuC+11] // convert C to bf16 in gwvw==1
buffer_store_short v19, v43, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v46, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v45, v[vgprValuC+19]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v27, v14
v_cvt_pk_bf16_f32 v27, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v27, v47, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+20], v50, v[vgprValuC+20]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v49, v[vgprValuC+20]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v28, v14
v_cvt_pk_bf16_f32 v28, v[vgprValuC+20], v[vgprValuC+20] // convert C to bf16 in gwvw==1
buffer_store_short v28, v51, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+21], v54, v[vgprValuC+21]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v53, v[vgprValuC+21]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v29, v14
v_cvt_pk_bf16_f32 v29, v[vgprValuC+21], v[vgprValuC+21] // convert C to bf16 in gwvw==1
buffer_store_short v29, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+22], v58, v[vgprValuC+22]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v57, v[vgprValuC+22]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v30, v14
v_cvt_pk_bf16_f32 v30, v[vgprValuC+22], v[vgprValuC+22] // convert C to bf16 in gwvw==1
buffer_store_short v30, v59, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+23], v62, v[vgprValuC+23]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v61, v[vgprValuC+23]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v31, v14
v_cvt_pk_bf16_f32 v31, v[vgprValuC+23], v[vgprValuC+23] // convert C to bf16 in gwvw==1
buffer_store_short v31, v63, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+24], v66, v[vgprValuC+24]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v65, v[vgprValuC+24]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v32, v14
v_cvt_pk_bf16_f32 v32, v[vgprValuC+24], v[vgprValuC+24] // convert C to bf16 in gwvw==1
buffer_store_short v32, v67, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+25], v38, v[vgprValuC+25]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v37, v[vgprValuC+25]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v33, v14
v_cvt_pk_bf16_f32 v33, v[vgprValuC+25], v[vgprValuC+25] // convert C to bf16 in gwvw==1
buffer_store_short v33, v69, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+26], v42, v[vgprValuC+26]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v41, v[vgprValuC+26]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v34, v14
v_cvt_pk_bf16_f32 v34, v[vgprValuC+26], v[vgprValuC+26] // convert C to bf16 in gwvw==1
buffer_store_short v34, v71, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+27], v46, v[vgprValuC+27]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v45, v[vgprValuC+27]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v35, v14
v_cvt_pk_bf16_f32 v35, v[vgprValuC+27], v[vgprValuC+27] // convert C to bf16 in gwvw==1
buffer_store_short v35, v73, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+28], v50, v[vgprValuC+28]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v49, v[vgprValuC+28]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v36, v14
v_cvt_pk_bf16_f32 v36, v[vgprValuC+28], v[vgprValuC+28] // convert C to bf16 in gwvw==1
buffer_store_short v36, v75, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (1,1,0,0:vw1); (1,1,0,1:vw1); (1,1,0,2:vw1); (1,1,0,3:vw1); (2,0,0,0:vw1); (2,0,0,1:vw1); (2,0,0,2:vw1); (2,0,0,3:vw1); (2,1,0,0:vw1); (2,1,0,1:vw1); (2,1,0,2:vw1); (2,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v18, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v40, v14, s72
v_lshlrev_b32 v40, 0x2, v40                        // Bias address scaled by BPE
ds_read_b32 v37, v40 offset:0                      // load Bias
ds_read_b32 v38, v40 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v39, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v39, v18, v39, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v44, v14, s72
v_lshlrev_b32 v44, 0x2, v44                        // Bias address scaled by BPE
ds_read_b32 v41, v44 offset:0                      // load Bias
ds_read_b32 v42, v44 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v43, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v43, v18, v43, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v48, v14, s72
v_lshlrev_b32 v48, 0x2, v48                        // Bias address scaled by BPE
ds_read_b32 v45, v48 offset:0                      // load Bias
ds_read_b32 v46, v48 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v47, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v18, v47, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v52, v14, s72
v_lshlrev_b32 v52, 0x2, v52                        // Bias address scaled by BPE
ds_read_b32 v49, v52 offset:0                      // load Bias
ds_read_b32 v50, v52 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v51, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v51, v18, v51, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v56, v9, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v55, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v60, v14, s72
v_lshlrev_b32 v60, 0x2, v60                        // Bias address scaled by BPE
ds_read_b32 v57, v60 offset:0                      // load Bias
ds_read_b32 v58, v60 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v59, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v59, v18, v59, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v64, v14, s72
v_lshlrev_b32 v64, 0x2, v64                        // Bias address scaled by BPE
ds_read_b32 v61, v64 offset:0                      // load Bias
ds_read_b32 v62, v64 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v63, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v63, v18, v63, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v68, v14, s72
v_lshlrev_b32 v68, 0x2, v68                        // Bias address scaled by BPE
ds_read_b32 v65, v68 offset:0                      // load Bias
ds_read_b32 v66, v68 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v67, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v67, v18, v67, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v70, v14, s72
v_lshlrev_b32 v70, 0x2, v70                        // Bias address scaled by BPE
v_add_lshl_u32 v69, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v69, v18, v69, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v72, v14, s72
v_lshlrev_b32 v72, 0x2, v72                        // Bias address scaled by BPE
v_add_lshl_u32 v71, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v71, v18, v71, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v74, v14, s72
v_lshlrev_b32 v74, 0x2, v74                        // Bias address scaled by BPE
v_add_lshl_u32 v73, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v73, v18, v73, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v76, v14, s72
v_lshlrev_b32 v76, 0x2, v76                        // Bias address scaled by BPE
v_add_lshl_u32 v75, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc12           // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+11], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+19], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+20], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+21], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+22], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+23], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+24], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+25], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+26], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+27], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+28], acc23          // copy acc to vreg[23]

/* rC *= alpha batchElements=[(1, 1, 0, 0), (1, 1, 0, 1), (1, 1, 0, 2), (1, 1, 0, 3), (2, 0, 0, 0), (2, 0, 0, 1), (2, 0, 0, 2), (2, 0, 0, 3), (2, 1, 0, 0), (2, 1, 0, 1), (2, 1, 0, 2), (2, 1, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+11], s[sgprAlpha], v[vgprValuC+11] // *= alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+19] // *= alpha
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_mul_f32 v[vgprValuC+28], s[sgprAlpha], v[vgprValuC+28] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v38, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_add_f32 v14, v37, v[vgprValuC+5]                 // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v13, v14
v_cvt_pk_bf16_f32 v13, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v13, v39, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+11], v42, v[vgprValuC+11]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v41, v[vgprValuC+11]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v19, v14
v_cvt_pk_bf16_f32 v19, v[vgprValuC+11], v[vgprValuC+11] // convert C to bf16 in gwvw==1
buffer_store_short v19, v43, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v46, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v45, v[vgprValuC+19]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v27, v14
v_cvt_pk_bf16_f32 v27, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v27, v47, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+20], v50, v[vgprValuC+20]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v49, v[vgprValuC+20]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v28, v14
v_cvt_pk_bf16_f32 v28, v[vgprValuC+20], v[vgprValuC+20] // convert C to bf16 in gwvw==1
buffer_store_short v28, v51, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+21], v54, v[vgprValuC+21]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v53, v[vgprValuC+21]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v29, v14
v_cvt_pk_bf16_f32 v29, v[vgprValuC+21], v[vgprValuC+21] // convert C to bf16 in gwvw==1
buffer_store_short v29, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+22], v58, v[vgprValuC+22]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v57, v[vgprValuC+22]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v30, v14
v_cvt_pk_bf16_f32 v30, v[vgprValuC+22], v[vgprValuC+22] // convert C to bf16 in gwvw==1
buffer_store_short v30, v59, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+23], v62, v[vgprValuC+23]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v61, v[vgprValuC+23]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v31, v14
v_cvt_pk_bf16_f32 v31, v[vgprValuC+23], v[vgprValuC+23] // convert C to bf16 in gwvw==1
buffer_store_short v31, v63, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+24], v66, v[vgprValuC+24]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v65, v[vgprValuC+24]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v32, v14
v_cvt_pk_bf16_f32 v32, v[vgprValuC+24], v[vgprValuC+24] // convert C to bf16 in gwvw==1
buffer_store_short v32, v67, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+25], v38, v[vgprValuC+25]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v37, v[vgprValuC+25]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v33, v14
v_cvt_pk_bf16_f32 v33, v[vgprValuC+25], v[vgprValuC+25] // convert C to bf16 in gwvw==1
buffer_store_short v33, v69, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+26], v42, v[vgprValuC+26]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v41, v[vgprValuC+26]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v34, v14
v_cvt_pk_bf16_f32 v34, v[vgprValuC+26], v[vgprValuC+26] // convert C to bf16 in gwvw==1
buffer_store_short v34, v71, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+27], v46, v[vgprValuC+27]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v45, v[vgprValuC+27]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v35, v14
v_cvt_pk_bf16_f32 v35, v[vgprValuC+27], v[vgprValuC+27] // convert C to bf16 in gwvw==1
buffer_store_short v35, v73, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+28], v50, v[vgprValuC+28]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v49, v[vgprValuC+28]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v36, v14
v_cvt_pk_bf16_f32 v36, v[vgprValuC+28], v[vgprValuC+28] // convert C to bf16 in gwvw==1
buffer_store_short v36, v75, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (3,0,0,0:vw1); (3,0,0,1:vw1); (3,0,0,2:vw1); (3,0,0,3:vw1); (3,1,0,0:vw1); (3,1,0,1:vw1); (3,1,0,2:vw1); (3,1,0,3:vw1); (4,0,0,0:vw1); (4,0,0,1:vw1); (4,0,0,2:vw1); (4,0,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v18, BufferOOB
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v40, v9, s72
v_lshlrev_b32 v40, 0x2, v40                        // Bias address scaled by BPE
ds_read_b32 v37, v40 offset:0                      // load Bias
ds_read_b32 v38, v40 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v39, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v39, v18, v39, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v44, v14, s72
v_lshlrev_b32 v44, 0x2, v44                        // Bias address scaled by BPE
ds_read_b32 v41, v44 offset:0                      // load Bias
ds_read_b32 v42, v44 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v43, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v43, v18, v43, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v48, v14, s72
v_lshlrev_b32 v48, 0x2, v48                        // Bias address scaled by BPE
ds_read_b32 v45, v48 offset:0                      // load Bias
ds_read_b32 v46, v48 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v47, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v18, v47, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v52, v14, s72
v_lshlrev_b32 v52, 0x2, v52                        // Bias address scaled by BPE
ds_read_b32 v49, v52 offset:0                      // load Bias
ds_read_b32 v50, v52 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v51, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v51, v18, v51, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v56, v14, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v55, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v60, v14, s72
v_lshlrev_b32 v60, 0x2, v60                        // Bias address scaled by BPE
ds_read_b32 v57, v60 offset:0                      // load Bias
ds_read_b32 v58, v60 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v59, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v59, v18, v59, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v64, v14, s72
v_lshlrev_b32 v64, 0x2, v64                        // Bias address scaled by BPE
ds_read_b32 v61, v64 offset:0                      // load Bias
ds_read_b32 v62, v64 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v63, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v63, v18, v63, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v68, v14, s72
v_lshlrev_b32 v68, 0x2, v68                        // Bias address scaled by BPE
ds_read_b32 v65, v68 offset:0                      // load Bias
ds_read_b32 v66, v68 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v67, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v67, v18, v67, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v70, v9, s72
v_lshlrev_b32 v70, 0x2, v70                        // Bias address scaled by BPE
v_add_lshl_u32 v69, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v69, v18, v69, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v72, v14, s72
v_lshlrev_b32 v72, 0x2, v72                        // Bias address scaled by BPE
v_add_lshl_u32 v71, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v71, v18, v71, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v74, v14, s72
v_lshlrev_b32 v74, 0x2, v74                        // Bias address scaled by BPE
v_add_lshl_u32 v73, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v73, v18, v73, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v76, v14, s72
v_lshlrev_b32 v76, 0x2, v76                        // Bias address scaled by BPE
v_add_lshl_u32 v75, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc24           // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+11], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+19], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+20], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+21], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+22], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+23], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+24], acc31          // copy acc to vreg[31]
v_accvgpr_read_b32 v[vgprValuC+25], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+26], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+27], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+28], acc35          // copy acc to vreg[35]

/* rC *= alpha batchElements=[(3, 0, 0, 0), (3, 0, 0, 1), (3, 0, 0, 2), (3, 0, 0, 3), (3, 1, 0, 0), (3, 1, 0, 1), (3, 1, 0, 2), (3, 1, 0, 3), (4, 0, 0, 0), (4, 0, 0, 1), (4, 0, 0, 2), (4, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+11], s[sgprAlpha], v[vgprValuC+11] // *= alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+19] // *= alpha
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_mul_f32 v[vgprValuC+28], s[sgprAlpha], v[vgprValuC+28] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v38, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_add_f32 v14, v37, v[vgprValuC+5]                 // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v13, v14
v_cvt_pk_bf16_f32 v13, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v13, v39, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+11], v42, v[vgprValuC+11]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v41, v[vgprValuC+11]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v19, v14
v_cvt_pk_bf16_f32 v19, v[vgprValuC+11], v[vgprValuC+11] // convert C to bf16 in gwvw==1
buffer_store_short v19, v43, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v46, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v45, v[vgprValuC+19]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v27, v14
v_cvt_pk_bf16_f32 v27, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v27, v47, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+20], v50, v[vgprValuC+20]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v49, v[vgprValuC+20]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v28, v14
v_cvt_pk_bf16_f32 v28, v[vgprValuC+20], v[vgprValuC+20] // convert C to bf16 in gwvw==1
buffer_store_short v28, v51, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+21], v54, v[vgprValuC+21]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v53, v[vgprValuC+21]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v29, v14
v_cvt_pk_bf16_f32 v29, v[vgprValuC+21], v[vgprValuC+21] // convert C to bf16 in gwvw==1
buffer_store_short v29, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+22], v58, v[vgprValuC+22]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v57, v[vgprValuC+22]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v30, v14
v_cvt_pk_bf16_f32 v30, v[vgprValuC+22], v[vgprValuC+22] // convert C to bf16 in gwvw==1
buffer_store_short v30, v59, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+23], v62, v[vgprValuC+23]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v61, v[vgprValuC+23]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v31, v14
v_cvt_pk_bf16_f32 v31, v[vgprValuC+23], v[vgprValuC+23] // convert C to bf16 in gwvw==1
buffer_store_short v31, v63, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+24], v66, v[vgprValuC+24]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v65, v[vgprValuC+24]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v32, v14
v_cvt_pk_bf16_f32 v32, v[vgprValuC+24], v[vgprValuC+24] // convert C to bf16 in gwvw==1
buffer_store_short v32, v67, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+25], v38, v[vgprValuC+25]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v37, v[vgprValuC+25]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v33, v14
v_cvt_pk_bf16_f32 v33, v[vgprValuC+25], v[vgprValuC+25] // convert C to bf16 in gwvw==1
buffer_store_short v33, v69, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+26], v42, v[vgprValuC+26]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v41, v[vgprValuC+26]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v34, v14
v_cvt_pk_bf16_f32 v34, v[vgprValuC+26], v[vgprValuC+26] // convert C to bf16 in gwvw==1
buffer_store_short v34, v71, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+27], v46, v[vgprValuC+27]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v45, v[vgprValuC+27]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v35, v14
v_cvt_pk_bf16_f32 v35, v[vgprValuC+27], v[vgprValuC+27] // convert C to bf16 in gwvw==1
buffer_store_short v35, v73, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+28], v50, v[vgprValuC+28]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v49, v[vgprValuC+28]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v36, v14
v_cvt_pk_bf16_f32 v36, v[vgprValuC+28], v[vgprValuC+28] // convert C to bf16 in gwvw==1
buffer_store_short v36, v75, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (4,1,0,0:vw1); (4,1,0,1:vw1); (4,1,0,2:vw1); (4,1,0,3:vw1); (5,0,0,0:vw1); (5,0,0,1:vw1); (5,0,0,2:vw1); (5,0,0,3:vw1); (5,1,0,0:vw1); (5,1,0,1:vw1); (5,1,0,2:vw1); (5,1,0,3:vw1) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v18, BufferOOB
/* (d1,vc1,d0,vc0)=(4,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v40, v14, s72
v_lshlrev_b32 v40, 0x2, v40                        // Bias address scaled by BPE
ds_read_b32 v37, v40 offset:0                      // load Bias
ds_read_b32 v38, v40 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v39, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v39, v18, v39, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v44, v14, s72
v_lshlrev_b32 v44, 0x2, v44                        // Bias address scaled by BPE
ds_read_b32 v41, v44 offset:0                      // load Bias
ds_read_b32 v42, v44 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v43, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v43, v18, v43, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v48, v14, s72
v_lshlrev_b32 v48, 0x2, v48                        // Bias address scaled by BPE
ds_read_b32 v45, v48 offset:0                      // load Bias
ds_read_b32 v46, v48 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v47, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v47, v18, v47, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v52, v14, s72
v_lshlrev_b32 v52, 0x2, v52                        // Bias address scaled by BPE
ds_read_b32 v49, v52 offset:0                      // load Bias
ds_read_b32 v50, v52 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v51, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v51, v18, v51, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v56, v9, s72
v_lshlrev_b32 v56, 0x2, v56                        // Bias address scaled by BPE
ds_read_b32 v53, v56 offset:0                      // load Bias
ds_read_b32 v54, v56 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v55, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v55, v18, v55, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,1) */
v_add_co_u32 v14, vcc, v9, 1                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v60, v14, s72
v_lshlrev_b32 v60, 0x2, v60                        // Bias address scaled by BPE
ds_read_b32 v57, v60 offset:0                      // load Bias
ds_read_b32 v58, v60 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v59, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v59, v18, v59, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,2) */
v_add_co_u32 v14, vcc, v9, 2                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v64, v14, s72
v_lshlrev_b32 v64, 0x2, v64                        // Bias address scaled by BPE
ds_read_b32 v61, v64 offset:0                      // load Bias
ds_read_b32 v62, v64 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v63, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v63, v18, v63, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,3) */
v_add_co_u32 v14, vcc, v9, 3                       // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v68, v14, s72
v_lshlrev_b32 v68, 0x2, v68                        // Bias address scaled by BPE
ds_read_b32 v65, v68 offset:0                      // load Bias
ds_read_b32 v66, v68 offset:1024                   // load scaleAlpha
v_add_lshl_u32 v67, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v67, v18, v67, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v70, v14, s72
v_lshlrev_b32 v70, 0x2, v70                        // Bias address scaled by BPE
v_add_lshl_u32 v69, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v69, v18, v69, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,1) */
v_add_co_u32 v14, vcc, v9, 17                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v72, v14, s72
v_lshlrev_b32 v72, 0x2, v72                        // Bias address scaled by BPE
v_add_lshl_u32 v71, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v71, v18, v71, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,2) */
v_add_co_u32 v14, vcc, v9, 18                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v74, v14, s72
v_lshlrev_b32 v74, 0x2, v74                        // Bias address scaled by BPE
v_add_lshl_u32 v73, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v73, v18, v73, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,3) */
v_add_co_u32 v14, vcc, v9, 19                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v76, v14, s72
v_lshlrev_b32 v76, 0x2, v76                        // Bias address scaled by BPE
v_add_lshl_u32 v75, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v75, v18, v75, s[76:77]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc36           // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+11], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+19], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+20], acc39          // copy acc to vreg[39]
v_accvgpr_read_b32 v[vgprValuC+21], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+22], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+23], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+24], acc43          // copy acc to vreg[43]
v_accvgpr_read_b32 v[vgprValuC+25], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+26], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+27], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+28], acc47          // copy acc to vreg[47]

/* rC *= alpha batchElements=[(4, 1, 0, 0), (4, 1, 0, 1), (4, 1, 0, 2), (4, 1, 0, 3), (5, 0, 0, 0), (5, 0, 0, 1), (5, 0, 0, 2), (5, 0, 0, 3), (5, 1, 0, 0), (5, 1, 0, 1), (5, 1, 0, 2), (5, 1, 0, 3)] */
v_mul_f32 v[vgprValuC+5], s[sgprAlpha], v[vgprValuC+5] // *= alpha
v_mul_f32 v[vgprValuC+11], s[sgprAlpha], v[vgprValuC+11] // *= alpha
v_mul_f32 v[vgprValuC+19], s[sgprAlpha], v[vgprValuC+19] // *= alpha
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_mul_f32 v[vgprValuC+28], s[sgprAlpha], v[vgprValuC+28] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+5], v38, v[vgprValuC+5]      // *= ScaleAlphaVecVMul
v_add_f32 v14, v37, v[vgprValuC+5]                 // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v13, v14
v_cvt_pk_bf16_f32 v13, v[vgprValuC+5], v[vgprValuC+5] // convert C to bf16 in gwvw==1
buffer_store_short v13, v39, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+11], v42, v[vgprValuC+11]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v41, v[vgprValuC+11]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v19, v14
v_cvt_pk_bf16_f32 v19, v[vgprValuC+11], v[vgprValuC+11] // convert C to bf16 in gwvw==1
buffer_store_short v19, v43, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+19], v46, v[vgprValuC+19]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v45, v[vgprValuC+19]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v27, v14
v_cvt_pk_bf16_f32 v27, v[vgprValuC+19], v[vgprValuC+19] // convert C to bf16 in gwvw==1
buffer_store_short v27, v47, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+20], v50, v[vgprValuC+20]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v49, v[vgprValuC+20]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v28, v14
v_cvt_pk_bf16_f32 v28, v[vgprValuC+20], v[vgprValuC+20] // convert C to bf16 in gwvw==1
buffer_store_short v28, v51, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+21], v54, v[vgprValuC+21]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v53, v[vgprValuC+21]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v29, v14
v_cvt_pk_bf16_f32 v29, v[vgprValuC+21], v[vgprValuC+21] // convert C to bf16 in gwvw==1
buffer_store_short v29, v55, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+22], v58, v[vgprValuC+22]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v57, v[vgprValuC+22]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v30, v14
v_cvt_pk_bf16_f32 v30, v[vgprValuC+22], v[vgprValuC+22] // convert C to bf16 in gwvw==1
buffer_store_short v30, v59, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+23], v62, v[vgprValuC+23]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v61, v[vgprValuC+23]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v31, v14
v_cvt_pk_bf16_f32 v31, v[vgprValuC+23], v[vgprValuC+23] // convert C to bf16 in gwvw==1
buffer_store_short v31, v63, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+24], v66, v[vgprValuC+24]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v65, v[vgprValuC+24]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v32, v14
v_cvt_pk_bf16_f32 v32, v[vgprValuC+24], v[vgprValuC+24] // convert C to bf16 in gwvw==1
buffer_store_short v32, v67, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+25], v38, v[vgprValuC+25]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v37, v[vgprValuC+25]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v33, v14
v_cvt_pk_bf16_f32 v33, v[vgprValuC+25], v[vgprValuC+25] // convert C to bf16 in gwvw==1
buffer_store_short v33, v69, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+26], v42, v[vgprValuC+26]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v41, v[vgprValuC+26]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v34, v14
v_cvt_pk_bf16_f32 v34, v[vgprValuC+26], v[vgprValuC+26] // convert C to bf16 in gwvw==1
buffer_store_short v34, v71, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+27], v46, v[vgprValuC+27]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v45, v[vgprValuC+27]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v35, v14
v_cvt_pk_bf16_f32 v35, v[vgprValuC+27], v[vgprValuC+27] // convert C to bf16 in gwvw==1
buffer_store_short v35, v73, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_mul_f32 v[vgprValuC+28], v50, v[vgprValuC+28]    // *= ScaleAlphaVecVMul
v_add_f32 v14, v49, v[vgprValuC+28]                // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b32 v36, v14
v_cvt_pk_bf16_f32 v36, v[vgprValuC+28], v[vgprValuC+28] // convert C to bf16 in gwvw==1
buffer_store_short v36, v75, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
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
label_GW_B0_FD0_VW4_Then_Deferred_3:
s_cmpk_eq_u32 s[sgprActivationType], 3             // activationType == 3
s_cbranch_scc1 label_To_Activation_Gelu_VW4_2_beta_0 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 5             // activationType == 5
s_cbranch_scc1 label_To_Activation_Relu_VW4_2_beta_0 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 6             // activationType == 6
s_cbranch_scc1 label_To_Activation_Sigmoid_VW4_2_beta_0 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 11            // activationType == 11
s_cbranch_scc1 label_To_Activation_Silu_VW4_2_beta_0 // Branch if true
s_cmpk_eq_u32 s[sgprActivationType], 13            // activationType == 13
s_cbranch_scc1 label_To_Activation_Clamp_VW4_2_beta_0 // Branch if true
label_To_Activation_None_VW4_2_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_None_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_6
label_To_Activation_Gelu_VW4_2_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Gelu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_6
label_To_Activation_Relu_VW4_2_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Relu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_6
label_To_Activation_Sigmoid_VW4_2_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Sigmoid_VW4_2, 4   // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_6
label_To_Activation_Silu_VW4_2_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Silu_VW4_2, 4      // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_6
label_To_Activation_Clamp_VW4_2_beta_0:
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s64, label_Activation_Clamp_VW4_2, 4     // target branch offset
s_add_u32 s8, s8, s64                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_branch label_ActivationSetPCAddrEnd_6
label_ActivationSetPCAddrEnd_6:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=12 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (2,0,0,0:vw4); (2,1,0,0:vw4); (3,0,0,0:vw4); (3,1,0,0:vw4); (4,0,0,0:vw4); (4,1,0,0:vw4); (5,0,0,0:vw4); (5,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v18, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v19, v9, s72
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[76:79], v19 offset:0                // load Bias
ds_read_b128 v[80:83], v19 offset:1024             // load scaleAlpha
v_add_lshl_u32 v13, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v13, v18, v13, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v92, v14, s72
v_lshlrev_b32 v92, 0x2, v92                        // Bias address scaled by BPE
ds_read_b128 v[84:87], v92 offset:0                // load Bias
ds_read_b128 v[88:91], v92 offset:1024             // load scaleAlpha
v_add_lshl_u32 v27, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v27, v18, v27, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v94, v9, s72
v_lshlrev_b32 v94, 0x2, v94                        // Bias address scaled by BPE
v_add_lshl_u32 v93, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v93, v18, v93, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v96, v14, s72
v_lshlrev_b32 v96, 0x2, v96                        // Bias address scaled by BPE
v_add_lshl_u32 v95, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v95, v18, v95, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v98, v9, s72
v_lshlrev_b32 v98, 0x2, v98                        // Bias address scaled by BPE
v_add_lshl_u32 v97, v12, v9, 1                     // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v97, v18, v97, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(2,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v100, v14, s72
v_lshlrev_b32 v100, 0x2, v100                      // Bias address scaled by BPE
v_add_lshl_u32 v99, v12, v14, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v99, v18, v99, s[76:77]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v102, v9, s72
v_lshlrev_b32 v102, 0x2, v102                      // Bias address scaled by BPE
v_add_lshl_u32 v101, v12, v9, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v101, v18, v101, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(3,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v104, v14, s72
v_lshlrev_b32 v104, 0x2, v104                      // Bias address scaled by BPE
v_add_lshl_u32 v103, v12, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v103, v18, v103, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v106, v9, s72
v_lshlrev_b32 v106, 0x2, v106                      // Bias address scaled by BPE
v_add_lshl_u32 v105, v12, v9, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v105, v18, v105, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(4,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v108, v14, s72
v_lshlrev_b32 v108, 0x2, v108                      // Bias address scaled by BPE
v_add_lshl_u32 v107, v12, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v107, v18, v107, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,0,0) */
v_add_co_u32 v10, vcc, v10, 16                     // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s72, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v11, v11, s72                            // ROWINC- Move cinRowPtr to next row
s_mul_i32 s72, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v12, v12, s72                            // Move coutRowPtrD to next row
v_cmp_lt_u32 s[72:73], v9, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v110, v9, s72
v_lshlrev_b32 v110, 0x2, v110                      // Bias address scaled by BPE
v_add_lshl_u32 v109, v12, v9, 1                    // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v109, v18, v109, s[76:77]            // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(5,0,1,0) */
v_add_co_u32 v14, vcc, v9, 16                      // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[72:73], v14, s[sgprSizeI]           // coord0 < size0
v_cmp_lt_u32 s[76:77], v10, s[sgprSizeJ]           // coord1 < size1
s_and_b64 s[76:77], s[72:73], s[76:77]             // in0 && in1
s_mul_i32 s72, 128, s[sgprWorkGroup0]              // wgp0 * MT0
v_sub_u32 v112, v14, s72
v_lshlrev_b32 v112, 0x2, v112                      // Bias address scaled by BPE
v_add_lshl_u32 v111, v12, v14, 1                   // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v111, v18, v111, s[76:77]            // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+28], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+29], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+30], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+31], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+32], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+33], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+34], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+35], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+36], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+37], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+38], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+39], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+40], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+41], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+42], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+43], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+44], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+45], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+46], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+47], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+48], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+49], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+50], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+51], acc31          // copy acc to vreg[31]
v_accvgpr_read_b32 v[vgprValuC+52], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+53], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+54], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+55], acc35          // copy acc to vreg[35]
v_accvgpr_read_b32 v[vgprValuC+56], acc36          // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+57], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+58], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+59], acc39          // copy acc to vreg[39]
v_accvgpr_read_b32 v[vgprValuC+60], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+61], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+62], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+63], acc43          // copy acc to vreg[43]
v_accvgpr_read_b32 v[vgprValuC+64], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+65], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+66], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+67], acc47          // copy acc to vreg[47]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (2, 0, 0, 0), (2, 1, 0, 0), (3, 0, 0, 0), (3, 1, 0, 0), (4, 0, 0, 0), (4, 1, 0, 0), (5, 0, 0, 0), (5, 1, 0, 0)] */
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
v_pk_mul_f32 v[vgprValuC+48:vgprValuC+48+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+48:vgprValuC+48+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+50:vgprValuC+50+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+50:vgprValuC+50+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+52:vgprValuC+52+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+52:vgprValuC+52+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+54:vgprValuC+54+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+54:vgprValuC+54+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+56:vgprValuC+56+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+56:vgprValuC+56+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+58:vgprValuC+58+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+58:vgprValuC+58+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+60:vgprValuC+60+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+60:vgprValuC+60+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+62:vgprValuC+62+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+62:vgprValuC+62+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+64:vgprValuC+64+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+64:vgprValuC+64+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+66:vgprValuC+66+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+66:vgprValuC+66+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[80:81], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[82:83], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+22:vgprValuC+22+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[28:29], v[14:15]
v_mov_b64 v[30:31], v[16:17]
v_cvt_pk_bf16_f32 v28, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v29, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[28:29], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[88:89], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[90:91], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+26:vgprValuC+26+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[32:33], v[14:15]
v_mov_b64 v[34:35], v[16:17]
v_cvt_pk_bf16_f32 v32, v[vgprValuC+24], v[vgprValuC+25] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v33, v[vgprValuC+26], v[vgprValuC+27] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[32:33], v27, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+28:vgprValuC+28+1], v[80:81], v[vgprValuC+28:vgprValuC+28+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+30:vgprValuC+30+1], v[82:83], v[vgprValuC+30:vgprValuC+30+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+28:vgprValuC+28+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+30:vgprValuC+30+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[36:37], v[14:15]
v_mov_b64 v[38:39], v[16:17]
v_cvt_pk_bf16_f32 v36, v[vgprValuC+28], v[vgprValuC+29] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v37, v[vgprValuC+30], v[vgprValuC+31] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[36:37], v93, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+32:vgprValuC+32+1], v[88:89], v[vgprValuC+32:vgprValuC+32+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+34:vgprValuC+34+1], v[90:91], v[vgprValuC+34:vgprValuC+34+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+32:vgprValuC+32+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+34:vgprValuC+34+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[40:41], v[14:15]
v_mov_b64 v[42:43], v[16:17]
v_cvt_pk_bf16_f32 v40, v[vgprValuC+32], v[vgprValuC+33] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v41, v[vgprValuC+34], v[vgprValuC+35] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[40:41], v95, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+36:vgprValuC+36+1], v[80:81], v[vgprValuC+36:vgprValuC+36+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+38:vgprValuC+38+1], v[82:83], v[vgprValuC+38:vgprValuC+38+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+36:vgprValuC+36+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+38:vgprValuC+38+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[44:45], v[14:15]
v_mov_b64 v[46:47], v[16:17]
v_cvt_pk_bf16_f32 v44, v[vgprValuC+36], v[vgprValuC+37] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v45, v[vgprValuC+38], v[vgprValuC+39] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[44:45], v97, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+40:vgprValuC+40+1], v[88:89], v[vgprValuC+40:vgprValuC+40+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+42:vgprValuC+42+1], v[90:91], v[vgprValuC+42:vgprValuC+42+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+40:vgprValuC+40+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+42:vgprValuC+42+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[48:49], v[14:15]
v_mov_b64 v[50:51], v[16:17]
v_cvt_pk_bf16_f32 v48, v[vgprValuC+40], v[vgprValuC+41] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v49, v[vgprValuC+42], v[vgprValuC+43] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[48:49], v99, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+44:vgprValuC+44+1], v[80:81], v[vgprValuC+44:vgprValuC+44+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+46:vgprValuC+46+1], v[82:83], v[vgprValuC+46:vgprValuC+46+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+44:vgprValuC+44+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+46:vgprValuC+46+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[52:53], v[14:15]
v_mov_b64 v[54:55], v[16:17]
v_cvt_pk_bf16_f32 v52, v[vgprValuC+44], v[vgprValuC+45] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v53, v[vgprValuC+46], v[vgprValuC+47] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[52:53], v101, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+48:vgprValuC+48+1], v[88:89], v[vgprValuC+48:vgprValuC+48+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+50:vgprValuC+50+1], v[90:91], v[vgprValuC+50:vgprValuC+50+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+48:vgprValuC+48+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+50:vgprValuC+50+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[56:57], v[14:15]
v_mov_b64 v[58:59], v[16:17]
v_cvt_pk_bf16_f32 v56, v[vgprValuC+48], v[vgprValuC+49] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v57, v[vgprValuC+50], v[vgprValuC+51] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[56:57], v103, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+52:vgprValuC+52+1], v[80:81], v[vgprValuC+52:vgprValuC+52+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+54:vgprValuC+54+1], v[82:83], v[vgprValuC+54:vgprValuC+54+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+52:vgprValuC+52+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+54:vgprValuC+54+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[60:61], v[14:15]
v_mov_b64 v[62:63], v[16:17]
v_cvt_pk_bf16_f32 v60, v[vgprValuC+52], v[vgprValuC+53] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v61, v[vgprValuC+54], v[vgprValuC+55] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[60:61], v105, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+56:vgprValuC+56+1], v[88:89], v[vgprValuC+56:vgprValuC+56+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+58:vgprValuC+58+1], v[90:91], v[vgprValuC+58:vgprValuC+58+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+56:vgprValuC+56+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+58:vgprValuC+58+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[64:65], v[14:15]
v_mov_b64 v[66:67], v[16:17]
v_cvt_pk_bf16_f32 v64, v[vgprValuC+56], v[vgprValuC+57] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v65, v[vgprValuC+58], v[vgprValuC+59] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[64:65], v107, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+60:vgprValuC+60+1], v[80:81], v[vgprValuC+60:vgprValuC+60+1] // *= ScaleAlphaVecVMulPK(80)(0)
v_pk_mul_f32 v[vgprValuC+62:vgprValuC+62+1], v[82:83], v[vgprValuC+62:vgprValuC+62+1] // *= ScaleAlphaVecVMulPK(80)(2)
v_pk_add_f32 v[14:15], v[76:77], v[vgprValuC+60:vgprValuC+60+1] // C += bias
v_pk_add_f32 v[16:17], v[78:79], v[vgprValuC+62:vgprValuC+62+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[68:69], v[14:15]
v_mov_b64 v[70:71], v[16:17]
v_cvt_pk_bf16_f32 v68, v[vgprValuC+60], v[vgprValuC+61] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v69, v[vgprValuC+62], v[vgprValuC+63] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[68:69], v109, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
v_pk_mul_f32 v[vgprValuC+64:vgprValuC+64+1], v[88:89], v[vgprValuC+64:vgprValuC+64+1] // *= ScaleAlphaVecVMulPK(88)(0)
v_pk_mul_f32 v[vgprValuC+66:vgprValuC+66+1], v[90:91], v[vgprValuC+66:vgprValuC+66+1] // *= ScaleAlphaVecVMulPK(88)(2)
v_pk_add_f32 v[14:15], v[84:85], v[vgprValuC+64:vgprValuC+64+1] // C += bias
v_pk_add_f32 v[16:17], v[86:87], v[vgprValuC+66:vgprValuC+66+1] // C += bias
s_swappc_b64 s[38:39], s[8:9]
v_mov_b64 v[72:73], v[14:15]
v_mov_b64 v[74:75], v[16:17]
v_cvt_pk_bf16_f32 v72, v[vgprValuC+64], v[vgprValuC+65] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v73, v[vgprValuC+66], v[vgprValuC+67] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[72:73], v111, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW4_Then_Deferred_Return_3, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_5           // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_3
label_DeferredReturnDir_5:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_3
label_GW_Partials_E0_Deferred:
.set vgprValuC, 0
v_readfirstlane_b32 s8, v7
s_mov_b64 s[sgprSrdWS:sgprSrdWS+1], s[sgprAddressWS:sgprAddressWS+1]
s_mov_b32 s[sgprSrdWS+2], BufferOOB
s_mov_b32 s[sgprSrdWS+3], Srd127_96

s_mul_i32 s9, 0xc000, s8                           // Offset to correct partials tile (low word)
s_mul_hi_u32 s38, 0xc000, s8                       // partials tile offset (high word) for 64-bit SRD
s_add_u32 s[sgprSrdWS+0], s[sgprSrdWS+0], s9       // add lo to SRD
s_addc_u32 s[sgprSrdWS+1], s[sgprSrdWS+1], s38     // add hi (offset high word + lo carry) to SRD

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=12 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 */

/******************************************/
/* Partials Write Batch #0 (d1,d0,vc1,vc0) = */
/*      (0,0,0,0:vw4); (0,1,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (2,0,0,0:vw4); (2,1,0,0:vw4); (3,0,0,0:vw4); (3,1,0,0:vw4); (4,0,0,0:vw4); (4,1,0,0:vw4); (5,0,0,0:vw4); (5,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_accvgpr_read_b32 v[vgprValuC+28], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+29], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+30], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+31], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+32], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+33], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+34], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+35], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+36], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+37], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+38], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+39], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+40], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+41], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+42], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+43], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+44], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+45], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+46], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+47], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+48], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+49], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+50], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+51], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+52], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+53], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+54], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+55], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+56], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+57], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+58], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+59], acc31          // copy acc to vreg[31]
v_accvgpr_read_b32 v[vgprValuC+60], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+61], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+62], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+63], acc35          // copy acc to vreg[35]
v_accvgpr_read_b32 v[vgprValuC+64], acc36          // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+65], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+66], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+67], acc39          // copy acc to vreg[39]
v_accvgpr_read_b32 v[vgprValuC+68], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+69], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+70], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+71], acc43          // copy acc to vreg[43]
v_accvgpr_read_b32 v[vgprValuC+72], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+73], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+74], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+75], acc47          // copy acc to vreg[47]
s_nop 1                                            // 2 wait states required before reading vgpr

/* apply mask, calc new C and issue writes */
v_mov_b32 v21, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v22, 0x7fff0000                          // fp32 Nan
v_mov_b32 v23, 0x7fff                              // rounding bias for bfloat16
v_lshlrev_b32 v13, 4, v[vgprSerial]                // v13 = v[vgprSerial] * 16
s_mov_b32 s64, 0                                   // Init sgpr offset
buffer_store_dwordx4 v[28:31], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_store_dwordx4 v[32:35], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_store_dwordx4 v[36:39], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_store_dwordx4 v[40:43], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_store_dwordx4 v[44:47], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_store_dwordx4 v[48:51], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_store_dwordx4 v[52:55], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_store_dwordx4 v[56:59], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_store_dwordx4 v[60:63], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_store_dwordx4 v[64:67], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_store_dwordx4 v[68:71], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_add_u32 s64, s64, 4096                           // Inc sgpr offset
buffer_store_dwordx4 v[72:75], v13, s[sgprSrdWS:sgprSrdWS+3], s64 offen offset:0 sc0 sc1 // addStore
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_waitcnt vmcnt(0)                                 // release: wait for partials stores before flag
s_barrier                                          // store all data before setting flag
v_readfirstlane_b32 s8, v7
s_lshl_b32 s64, s8, 2                              // flag offset based on physical partial slot
v_readfirstlane_b32 s8, v[vgprSerial]              // Wave 0 updates flags
s_cmp_eq_u32 s8, 0                                 // Check for wave 0
s_cbranch_scc0 label_SK_SkipFlagSet                // Skip flag set
s_mov_b32 s8, 1                                    // flag data
v_mov_b32 v27, s8                                  // move flag value to vgpr
v_mov_b32 v28, 0                                   // zero vaddr offset
s_mov_b64 s[72:73], s[sgprAddressFlags:sgprAddressFlags+1]
s_mov_b32 s74, BufferOOB
s_mov_b32 s75, Srd127_96
s_sub_u32 s38, 0, exec_lo
s_subb_u32 s39, 0, exec_hi
s_and_saveexec_b64 s[38:39], s[38:39]
buffer_store_dword v27, v28, s[72:75], s64 offen offset:0 sc0 sc1 // set flag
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
.set vgprValuC, 8
label_GW_B0_Deferred:
.set sgprAddressScaleA, UNDEF
.set sgprAddressScaleB, UNDEF
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprSrdScaleAlphaVec, UNDEF

/* hoisted 16bit dwordx4 store lane math (wave-invariant, once per store) */
v_and_b32 v23, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v23, 4, v23                          // lane_group = lane_id >> 4
v_lshlrev_b32 v23, 3, v23                          // vgprLaneGroupDelta = lane_group * 8
v_lshrrev_b32 v22, 3, v23                          // lane_group = vgprLaneGroupDelta >> 3
v_and_b32 v22, 1, v22                              // lane_group & 1
v_mul_lo_u32 v22, v22, 24                          // (lane_group&1)*12 rows = permlane16 row-byte delta
label_GW_B0_MB:
label_GW_B0_FD0_MB:

/* Edge/NonEdge store path check (M): Size % 128 > 0 -> Edge store; else -> NonEdge store */
s_and_b32 s64, 127, s[sgprSizeI]                   // s64 = s[sgprSizeI] % 128
s_add_u32 s65, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s65                // wg0 >= nwg0-1 ?
s_cselect_b32 s64, s64, 0                          // set rem
s_cmpk_gt_u32 s64, 0                               // rem > 0
s_cbranch_scc1 label_GW_B0_FD0_VW4_MB_Else         // jump if edges required

/* Edge/NonEdge store path check (N (isSize1)): Size % 96 > 0 -> Edge store; else -> NonEdge store */
s_mul_hi_u32 s67, s[sgprSizeJ], 89478486           // STATIC_DIV: divisor=96
s_mul_i32 s66, s[sgprSizeJ], 89478486              // tmp = dividend * magic
s_lshr_b64 s[66:67], s[66:67], 33                  // tmp = (dividend * magic) >> shift
s_mov_b32 s65, s66                                 // quotient
s_mul_i32 s66, s65, 96                             // quotient*divisor
s_sub_u32 s64, s[sgprSizeJ], s66                   // rReg = dividend - quotient*divisor
s_add_u32 s65, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s65                // wg1 >= nwg1-1
s_cselect_b32 s64, s64, 0                          // set rem
s_cmpk_gt_u32 s64, 0                               // rem > 0
s_cbranch_scc1 label_GW_B0_FD0_VW4_MB_Then         // jump if edges required
label_GW_B0_FD0_VW4_MB_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=12 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (0,1,0,0:vw4); (1,0,0,0:vw4); (1,1,0,0:vw4); (2,0,0,0:vw4); (2,1,0,0:vw4); (3,0,0,0:vw4); (3,1,0,0:vw4); (4,0,0,0:vw4); (4,1,0,0:vw4); (5,0,0,0:vw4); (5,1,0,0:vw4) */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
/* (d1,vc1,d0,vc0)=(0,0,1,0) */
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
/* (d1,vc1,d0,vc0)=(1,0,1,0) */
/* (d1,vc1,d0,vc0)=(2,0,0,0) */
/* (d1,vc1,d0,vc0)=(2,0,1,0) */
/* (d1,vc1,d0,vc0)=(3,0,0,0) */
/* (d1,vc1,d0,vc0)=(3,0,1,0) */
/* (d1,vc1,d0,vc0)=(4,0,0,0) */
/* (d1,vc1,d0,vc0)=(4,0,1,0) */
/* (d1,vc1,d0,vc0)=(5,0,0,0) */
/* (d1,vc1,d0,vc0)=(5,0,1,0) */
v_add_lshl_u32 v13, v12, v9, 2                     // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=9, coord0Vgpr=9 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]
v_accvgpr_read_b32 v[vgprValuC+28], acc8           // copy acc to vreg[8]
v_accvgpr_read_b32 v[vgprValuC+29], acc9           // copy acc to vreg[9]
v_accvgpr_read_b32 v[vgprValuC+30], acc10          // copy acc to vreg[10]
v_accvgpr_read_b32 v[vgprValuC+31], acc11          // copy acc to vreg[11]
v_accvgpr_read_b32 v[vgprValuC+32], acc12          // copy acc to vreg[12]
v_accvgpr_read_b32 v[vgprValuC+33], acc13          // copy acc to vreg[13]
v_accvgpr_read_b32 v[vgprValuC+34], acc14          // copy acc to vreg[14]
v_accvgpr_read_b32 v[vgprValuC+35], acc15          // copy acc to vreg[15]
v_accvgpr_read_b32 v[vgprValuC+36], acc16          // copy acc to vreg[16]
v_accvgpr_read_b32 v[vgprValuC+37], acc17          // copy acc to vreg[17]
v_accvgpr_read_b32 v[vgprValuC+38], acc18          // copy acc to vreg[18]
v_accvgpr_read_b32 v[vgprValuC+39], acc19          // copy acc to vreg[19]
v_accvgpr_read_b32 v[vgprValuC+40], acc20          // copy acc to vreg[20]
v_accvgpr_read_b32 v[vgprValuC+41], acc21          // copy acc to vreg[21]
v_accvgpr_read_b32 v[vgprValuC+42], acc22          // copy acc to vreg[22]
v_accvgpr_read_b32 v[vgprValuC+43], acc23          // copy acc to vreg[23]
v_accvgpr_read_b32 v[vgprValuC+44], acc24          // copy acc to vreg[24]
v_accvgpr_read_b32 v[vgprValuC+45], acc25          // copy acc to vreg[25]
v_accvgpr_read_b32 v[vgprValuC+46], acc26          // copy acc to vreg[26]
v_accvgpr_read_b32 v[vgprValuC+47], acc27          // copy acc to vreg[27]
v_accvgpr_read_b32 v[vgprValuC+48], acc28          // copy acc to vreg[28]
v_accvgpr_read_b32 v[vgprValuC+49], acc29          // copy acc to vreg[29]
v_accvgpr_read_b32 v[vgprValuC+50], acc30          // copy acc to vreg[30]
v_accvgpr_read_b32 v[vgprValuC+51], acc31          // copy acc to vreg[31]
v_accvgpr_read_b32 v[vgprValuC+52], acc32          // copy acc to vreg[32]
v_accvgpr_read_b32 v[vgprValuC+53], acc33          // copy acc to vreg[33]
v_accvgpr_read_b32 v[vgprValuC+54], acc34          // copy acc to vreg[34]
v_accvgpr_read_b32 v[vgprValuC+55], acc35          // copy acc to vreg[35]
v_accvgpr_read_b32 v[vgprValuC+56], acc36          // copy acc to vreg[36]
v_accvgpr_read_b32 v[vgprValuC+57], acc37          // copy acc to vreg[37]
v_accvgpr_read_b32 v[vgprValuC+58], acc38          // copy acc to vreg[38]
v_accvgpr_read_b32 v[vgprValuC+59], acc39          // copy acc to vreg[39]
v_accvgpr_read_b32 v[vgprValuC+60], acc40          // copy acc to vreg[40]
v_accvgpr_read_b32 v[vgprValuC+61], acc41          // copy acc to vreg[41]
v_accvgpr_read_b32 v[vgprValuC+62], acc42          // copy acc to vreg[42]
v_accvgpr_read_b32 v[vgprValuC+63], acc43          // copy acc to vreg[43]
v_accvgpr_read_b32 v[vgprValuC+64], acc44          // copy acc to vreg[44]
v_accvgpr_read_b32 v[vgprValuC+65], acc45          // copy acc to vreg[45]
v_accvgpr_read_b32 v[vgprValuC+66], acc46          // copy acc to vreg[46]
v_accvgpr_read_b32 v[vgprValuC+67], acc47          // copy acc to vreg[47]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (2, 0, 0, 0), (2, 1, 0, 0), (3, 0, 0, 0), (3, 1, 0, 0), (4, 0, 0, 0), (4, 1, 0, 0), (5, 0, 0, 0), (5, 1, 0, 0)] */

/* apply mask, calc new C and issue writes */
buffer_store_dwordx4 v[28:31], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[32:35], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // store D
s_mul_i32 s64, s[sgprStrideD1J], 64                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_store_dwordx4 v[36:39], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[40:43], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // store D
s_mul_i32 s64, s[sgprStrideD1J], 64                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_store_dwordx4 v[44:47], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[48:51], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // store D
s_mul_i32 s64, s[sgprStrideD1J], 64                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_store_dwordx4 v[52:55], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[56:59], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // store D
s_mul_i32 s64, s[sgprStrideD1J], 64                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_store_dwordx4 v[60:63], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[64:67], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // store D
s_mul_i32 s64, s[sgprStrideD1J], 64                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s64        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_store_dwordx4 v[68:71], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 // store D
buffer_store_dwordx4 v[72:75], v13, s[sgprSrdD:sgprSrdD+3], 0 offen offset:64 // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End_2                            // jump to end
label_GW_B0_FD0_VW4_MB_NonEdgeEnd:
label_GW_B0_FD0_VW4_MB_Then:
// edge store (deferred)
s_getpc_b64 s[64:65]                               // addr of next instr
s_add_i32 s66, label_GW_B0_FD0_VW4_Then_Deferred_2, 4 // target branch offset
s_cmp_ge_i32 s66, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_1             // jump when positive
s_abs_i32 s66, s66                                 // abs offset
s_sub_u32 s64, s64, s66                            // sub target branch offset
s_subb_u32 s65, s65, 0                             // sub high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_2
label_ThenDeferredDir_1:
s_add_u32 s64, s64, s66                            // add target branch offset
s_addc_u32 s65, s65, 0                             // add high and carry
s_setpc_b64 s[64:65]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_2
/* ============================================================ */
/*  Edge store B0 FD0 VW4 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW4_Then_Deferred_Return_2:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s15, label_GW_End_2, 4                   // target branch offset
s_cmp_ge_i32 s15, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_1       // jump when positive
s_abs_i32 s15, s15                                 // abs offset
s_sub_u32 s8, s8, s15                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_2
label_ThenDeferredReturnDir_1:
s_add_u32 s8, s8, s15                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_2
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
s_add_i32 s15, label_GW_End_2, 4                   // target branch offset
s_cmp_ge_i32 s15, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir         // jump when positive
s_abs_i32 s15, s15                                 // abs offset
s_sub_u32 s8, s8, s15                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_2
label_ThenDeferredReturnDir:
s_add_u32 s8, s8, s15                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_2
label_GW_End_2:
s_branch label_KernelEnd                           // skip over activation functions
label_Activation_None_VW4:
s_setpc_b64 s[58:59]
label_Activation_Gelu_VW4:
v_mul_f32 v174, 0x3d372713, v170                   // k1 * x
v_fma_f32 v174, v170, v174, 1.0                    // 1 + (k1 * x * x)
v_mul_f32 v174, v170, v174                         // x * (1 + k1 * x * x)
v_mul_f32 v174, 0x40135761, v174                   //  (fused 2.302208)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // e^2x + 1
v_rcp_f32 v174, v174                               // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v174, -2.0, v174, 2.0                    //  ( + 1 (fused))
v_mul_f32 v174, v170, v174                         // x * (1 + tanh(...))
v_mul_f32 v170, 0.5, v174                          // 0.5 * x * (1 + tanh(...))
v_mul_f32 v174, 0x3d372713, v171                   // k1 * x
v_fma_f32 v174, v171, v174, 1.0                    // 1 + (k1 * x * x)
v_mul_f32 v174, v171, v174                         // x * (1 + k1 * x * x)
v_mul_f32 v174, 0x40135761, v174                   //  (fused 2.302208)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // e^2x + 1
v_rcp_f32 v174, v174                               // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v174, -2.0, v174, 2.0                    //  ( + 1 (fused))
v_mul_f32 v174, v171, v174                         // x * (1 + tanh(...))
v_mul_f32 v171, 0.5, v174                          // 0.5 * x * (1 + tanh(...))
v_mul_f32 v174, 0x3d372713, v172                   // k1 * x
v_fma_f32 v174, v172, v174, 1.0                    // 1 + (k1 * x * x)
v_mul_f32 v174, v172, v174                         // x * (1 + k1 * x * x)
v_mul_f32 v174, 0x40135761, v174                   //  (fused 2.302208)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // e^2x + 1
v_rcp_f32 v174, v174                               // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v174, -2.0, v174, 2.0                    //  ( + 1 (fused))
v_mul_f32 v174, v172, v174                         // x * (1 + tanh(...))
v_mul_f32 v172, 0.5, v174                          // 0.5 * x * (1 + tanh(...))
v_mul_f32 v174, 0x3d372713, v173                   // k1 * x
v_fma_f32 v174, v173, v174, 1.0                    // 1 + (k1 * x * x)
v_mul_f32 v174, v173, v174                         // x * (1 + k1 * x * x)
v_mul_f32 v174, 0x40135761, v174                   //  (fused 2.302208)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // e^2x + 1
v_rcp_f32 v174, v174                               // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v174, -2.0, v174, 2.0                    //  ( + 1 (fused))
v_mul_f32 v174, v173, v174                         // x * (1 + tanh(...))
v_mul_f32 v173, 0.5, v174                          // 0.5 * x * (1 + tanh(...))
s_setpc_b64 s[58:59]
label_Activation_Relu_VW4:
v_max_f32 v170, v170, 0                            // x = max(0, x)
v_max_f32 v171, v171, 0                            // x = max(0, x)
v_max_f32 v172, v172, 0                            // x = max(0, x)
v_max_f32 v173, v173, 0                            // x = max(0, x)
s_setpc_b64 s[58:59]
label_Activation_Sigmoid_VW4:
v_mul_f32 v170, 0xbfb8aa3b, v170                   //  (fused -1.442695)
v_exp_f32 v170, v170                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v170, 1.0, v170                          // 1 + exp(-x)
v_rcp_f32 v170, v170                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v171, 0xbfb8aa3b, v171                   //  (fused -1.442695)
v_exp_f32 v171, v171                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v171, 1.0, v171                          // 1 + exp(-x)
v_rcp_f32 v171, v171                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v172, 0xbfb8aa3b, v172                   //  (fused -1.442695)
v_exp_f32 v172, v172                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v172, 1.0, v172                          // 1 + exp(-x)
v_rcp_f32 v172, v172                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v173, 0xbfb8aa3b, v173                   //  (fused -1.442695)
v_exp_f32 v173, v173                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v173, 1.0, v173                          // 1 + exp(-x)
v_rcp_f32 v173, v173                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
s_setpc_b64 s[58:59]
label_Activation_Silu_VW4:
v_mul_f32 v174, -1.4426950408889634, v170          //  (fused -1.442695)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // 1 + exp(-x)
v_rcp_f32 v174, v174                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v170, v170, v174                         // x / (1 + exp(-x))
v_mul_f32 v174, -1.4426950408889634, v171          //  (fused -1.442695)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // 1 + exp(-x)
v_rcp_f32 v174, v174                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v171, v171, v174                         // x / (1 + exp(-x))
v_mul_f32 v174, -1.4426950408889634, v172          //  (fused -1.442695)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // 1 + exp(-x)
v_rcp_f32 v174, v174                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v172, v172, v174                         // x / (1 + exp(-x))
v_mul_f32 v174, -1.4426950408889634, v173          //  (fused -1.442695)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // 1 + exp(-x)
v_rcp_f32 v174, v174                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v173, v173, v174                         // x / (1 + exp(-x))
s_setpc_b64 s[58:59]
label_Activation_Clamp_VW4:
v_min_f32 v170, s[sgpractivationBeta], v170        // min(x, beta)
v_max_f32 v170, s[sgpractivationAlpha], v170       // max(alpha, min(x, beta))
v_min_f32 v171, s[sgpractivationBeta], v171        // min(x, beta)
v_max_f32 v171, s[sgpractivationAlpha], v171       // max(alpha, min(x, beta))
v_min_f32 v172, s[sgpractivationBeta], v172        // min(x, beta)
v_max_f32 v172, s[sgpractivationAlpha], v172       // max(alpha, min(x, beta))
v_min_f32 v173, s[sgpractivationBeta], v173        // min(x, beta)
v_max_f32 v173, s[sgpractivationAlpha], v173       // max(alpha, min(x, beta))
s_setpc_b64 s[58:59]
label_Activation_None_VW4_1:
s_setpc_b64 s[58:59]
label_Activation_Gelu_VW4_1:
v_mul_f32 v174, 0x3d372713, v170                   // k1 * x
v_fma_f32 v174, v170, v174, 1.0                    // 1 + (k1 * x * x)
v_mul_f32 v174, v170, v174                         // x * (1 + k1 * x * x)
v_mul_f32 v174, 0x40135761, v174                   //  (fused 2.302208)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // e^2x + 1
v_rcp_f32 v174, v174                               // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v174, -2.0, v174, 2.0                    //  ( + 1 (fused))
v_mul_f32 v174, v170, v174                         // x * (1 + tanh(...))
v_mul_f32 v170, 0.5, v174                          // 0.5 * x * (1 + tanh(...))
v_mul_f32 v174, 0x3d372713, v171                   // k1 * x
v_fma_f32 v174, v171, v174, 1.0                    // 1 + (k1 * x * x)
v_mul_f32 v174, v171, v174                         // x * (1 + k1 * x * x)
v_mul_f32 v174, 0x40135761, v174                   //  (fused 2.302208)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // e^2x + 1
v_rcp_f32 v174, v174                               // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v174, -2.0, v174, 2.0                    //  ( + 1 (fused))
v_mul_f32 v174, v171, v174                         // x * (1 + tanh(...))
v_mul_f32 v171, 0.5, v174                          // 0.5 * x * (1 + tanh(...))
v_mul_f32 v174, 0x3d372713, v172                   // k1 * x
v_fma_f32 v174, v172, v174, 1.0                    // 1 + (k1 * x * x)
v_mul_f32 v174, v172, v174                         // x * (1 + k1 * x * x)
v_mul_f32 v174, 0x40135761, v174                   //  (fused 2.302208)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // e^2x + 1
v_rcp_f32 v174, v174                               // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v174, -2.0, v174, 2.0                    //  ( + 1 (fused))
v_mul_f32 v174, v172, v174                         // x * (1 + tanh(...))
v_mul_f32 v172, 0.5, v174                          // 0.5 * x * (1 + tanh(...))
v_mul_f32 v174, 0x3d372713, v173                   // k1 * x
v_fma_f32 v174, v173, v174, 1.0                    // 1 + (k1 * x * x)
v_mul_f32 v174, v173, v174                         // x * (1 + k1 * x * x)
v_mul_f32 v174, 0x40135761, v174                   //  (fused 2.302208)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // e^2x + 1
v_rcp_f32 v174, v174                               // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v174, -2.0, v174, 2.0                    //  ( + 1 (fused))
v_mul_f32 v174, v173, v174                         // x * (1 + tanh(...))
v_mul_f32 v173, 0.5, v174                          // 0.5 * x * (1 + tanh(...))
s_setpc_b64 s[58:59]
label_Activation_Relu_VW4_1:
v_max_f32 v170, v170, 0                            // x = max(0, x)
v_max_f32 v171, v171, 0                            // x = max(0, x)
v_max_f32 v172, v172, 0                            // x = max(0, x)
v_max_f32 v173, v173, 0                            // x = max(0, x)
s_setpc_b64 s[58:59]
label_Activation_Sigmoid_VW4_1:
v_mul_f32 v170, 0xbfb8aa3b, v170                   //  (fused -1.442695)
v_exp_f32 v170, v170                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v170, 1.0, v170                          // 1 + exp(-x)
v_rcp_f32 v170, v170                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v171, 0xbfb8aa3b, v171                   //  (fused -1.442695)
v_exp_f32 v171, v171                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v171, 1.0, v171                          // 1 + exp(-x)
v_rcp_f32 v171, v171                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v172, 0xbfb8aa3b, v172                   //  (fused -1.442695)
v_exp_f32 v172, v172                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v172, 1.0, v172                          // 1 + exp(-x)
v_rcp_f32 v172, v172                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v173, 0xbfb8aa3b, v173                   //  (fused -1.442695)
v_exp_f32 v173, v173                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v173, 1.0, v173                          // 1 + exp(-x)
v_rcp_f32 v173, v173                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
s_setpc_b64 s[58:59]
label_Activation_Silu_VW4_1:
v_mul_f32 v174, -1.4426950408889634, v170          //  (fused -1.442695)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // 1 + exp(-x)
v_rcp_f32 v174, v174                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v170, v170, v174                         // x / (1 + exp(-x))
v_mul_f32 v174, -1.4426950408889634, v171          //  (fused -1.442695)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // 1 + exp(-x)
v_rcp_f32 v174, v174                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v171, v171, v174                         // x / (1 + exp(-x))
v_mul_f32 v174, -1.4426950408889634, v172          //  (fused -1.442695)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // 1 + exp(-x)
v_rcp_f32 v174, v174                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v172, v172, v174                         // x / (1 + exp(-x))
v_mul_f32 v174, -1.4426950408889634, v173          //  (fused -1.442695)
v_exp_f32 v174, v174                               // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v174, 1.0, v174                          // 1 + exp(-x)
v_rcp_f32 v174, v174                               // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v173, v173, v174                         // x / (1 + exp(-x))
s_setpc_b64 s[58:59]
label_Activation_Clamp_VW4_1:
v_min_f32 v170, s[sgpractivationBeta], v170        // min(x, beta)
v_max_f32 v170, s[sgpractivationAlpha], v170       // max(alpha, min(x, beta))
v_min_f32 v171, s[sgpractivationBeta], v171        // min(x, beta)
v_max_f32 v171, s[sgpractivationAlpha], v171       // max(alpha, min(x, beta))
v_min_f32 v172, s[sgpractivationBeta], v172        // min(x, beta)
v_max_f32 v172, s[sgpractivationAlpha], v172       // max(alpha, min(x, beta))
v_min_f32 v173, s[sgpractivationBeta], v173        // min(x, beta)
v_max_f32 v173, s[sgpractivationAlpha], v173       // max(alpha, min(x, beta))
s_setpc_b64 s[58:59]
label_Activation_None_VW4_2:
s_setpc_b64 s[38:39]
label_Activation_Gelu_VW4_2:
v_mul_f32 v18, 0x3d372713, v14                     // k1 * x
v_fma_f32 v18, v14, v18, 1.0                       // 1 + (k1 * x * x)
v_mul_f32 v18, v14, v18                            // x * (1 + k1 * x * x)
v_mul_f32 v18, 0x40135761, v18                     //  (fused 2.302208)
v_exp_f32 v18, v18                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v18, 1.0, v18                            // e^2x + 1
v_rcp_f32 v18, v18                                 // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v18, -2.0, v18, 2.0                      //  ( + 1 (fused))
v_mul_f32 v18, v14, v18                            // x * (1 + tanh(...))
v_mul_f32 v14, 0.5, v18                            // 0.5 * x * (1 + tanh(...))
v_mul_f32 v18, 0x3d372713, v15                     // k1 * x
v_fma_f32 v18, v15, v18, 1.0                       // 1 + (k1 * x * x)
v_mul_f32 v18, v15, v18                            // x * (1 + k1 * x * x)
v_mul_f32 v18, 0x40135761, v18                     //  (fused 2.302208)
v_exp_f32 v18, v18                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v18, 1.0, v18                            // e^2x + 1
v_rcp_f32 v18, v18                                 // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v18, -2.0, v18, 2.0                      //  ( + 1 (fused))
v_mul_f32 v18, v15, v18                            // x * (1 + tanh(...))
v_mul_f32 v15, 0.5, v18                            // 0.5 * x * (1 + tanh(...))
v_mul_f32 v18, 0x3d372713, v16                     // k1 * x
v_fma_f32 v18, v16, v18, 1.0                       // 1 + (k1 * x * x)
v_mul_f32 v18, v16, v18                            // x * (1 + k1 * x * x)
v_mul_f32 v18, 0x40135761, v18                     //  (fused 2.302208)
v_exp_f32 v18, v18                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v18, 1.0, v18                            // e^2x + 1
v_rcp_f32 v18, v18                                 // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v18, -2.0, v18, 2.0                      //  ( + 1 (fused))
v_mul_f32 v18, v16, v18                            // x * (1 + tanh(...))
v_mul_f32 v16, 0.5, v18                            // 0.5 * x * (1 + tanh(...))
v_mul_f32 v18, 0x3d372713, v17                     // k1 * x
v_fma_f32 v18, v17, v18, 1.0                       // 1 + (k1 * x * x)
v_mul_f32 v18, v17, v18                            // x * (1 + k1 * x * x)
v_mul_f32 v18, 0x40135761, v18                     //  (fused 2.302208)
v_exp_f32 v18, v18                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v18, 1.0, v18                            // e^2x + 1
v_rcp_f32 v18, v18                                 // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v18, -2.0, v18, 2.0                      //  ( + 1 (fused))
v_mul_f32 v18, v17, v18                            // x * (1 + tanh(...))
v_mul_f32 v17, 0.5, v18                            // 0.5 * x * (1 + tanh(...))
s_setpc_b64 s[38:39]
label_Activation_Relu_VW4_2:
v_max_f32 v14, v14, 0                              // x = max(0, x)
v_max_f32 v15, v15, 0                              // x = max(0, x)
v_max_f32 v16, v16, 0                              // x = max(0, x)
v_max_f32 v17, v17, 0                              // x = max(0, x)
s_setpc_b64 s[38:39]
label_Activation_Sigmoid_VW4_2:
v_mul_f32 v14, 0xbfb8aa3b, v14                     //  (fused -1.442695)
v_exp_f32 v14, v14                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v14, 1.0, v14                            // 1 + exp(-x)
v_rcp_f32 v14, v14                                 // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v15, 0xbfb8aa3b, v15                     //  (fused -1.442695)
v_exp_f32 v15, v15                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v15, 1.0, v15                            // 1 + exp(-x)
v_rcp_f32 v15, v15                                 // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v16, 0xbfb8aa3b, v16                     //  (fused -1.442695)
v_exp_f32 v16, v16                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v16, 1.0, v16                            // 1 + exp(-x)
v_rcp_f32 v16, v16                                 // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v17, 0xbfb8aa3b, v17                     //  (fused -1.442695)
v_exp_f32 v17, v17                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v17, 1.0, v17                            // 1 + exp(-x)
v_rcp_f32 v17, v17                                 // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
s_setpc_b64 s[38:39]
label_Activation_Silu_VW4_2:
v_mul_f32 v18, -1.4426950408889634, v14            //  (fused -1.442695)
v_exp_f32 v18, v18                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v18, 1.0, v18                            // 1 + exp(-x)
v_rcp_f32 v18, v18                                 // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v14, v14, v18                            // x / (1 + exp(-x))
v_mul_f32 v18, -1.4426950408889634, v15            //  (fused -1.442695)
v_exp_f32 v18, v18                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v18, 1.0, v18                            // 1 + exp(-x)
v_rcp_f32 v18, v18                                 // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v15, v15, v18                            // x / (1 + exp(-x))
v_mul_f32 v18, -1.4426950408889634, v16            //  (fused -1.442695)
v_exp_f32 v18, v18                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v18, 1.0, v18                            // 1 + exp(-x)
v_rcp_f32 v18, v18                                 // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v16, v16, v18                            // x / (1 + exp(-x))
v_mul_f32 v18, -1.4426950408889634, v17            //  (fused -1.442695)
v_exp_f32 v18, v18                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v18, 1.0, v18                            // 1 + exp(-x)
v_rcp_f32 v18, v18                                 // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v17, v17, v18                            // x / (1 + exp(-x))
s_setpc_b64 s[38:39]
label_Activation_Clamp_VW4_2:
v_min_f32 v14, s[sgpractivationBeta], v14          // min(x, beta)
v_max_f32 v14, s[sgpractivationAlpha], v14         // max(alpha, min(x, beta))
v_min_f32 v15, s[sgpractivationBeta], v15          // min(x, beta)
v_max_f32 v15, s[sgpractivationAlpha], v15         // max(alpha, min(x, beta))
v_min_f32 v16, s[sgpractivationBeta], v16          // min(x, beta)
v_max_f32 v16, s[sgpractivationAlpha], v16         // max(alpha, min(x, beta))
v_min_f32 v17, s[sgpractivationBeta], v17          // min(x, beta)
v_max_f32 v17, s[sgpractivationAlpha], v17         // max(alpha, min(x, beta))
s_setpc_b64 s[38:39]
label_Activation_None_VW1:
s_setpc_b64 s[38:39]
label_Activation_Gelu_VW1:
v_mul_f32 v18, 0x3d372713, v14                     // k1 * x
v_fma_f32 v18, v14, v18, 1.0                       // 1 + (k1 * x * x)
v_mul_f32 v18, v14, v18                            // x * (1 + k1 * x * x)
v_mul_f32 v18, 0x40135761, v18                     //  (fused 2.302208)
v_exp_f32 v18, v18                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v18, 1.0, v18                            // e^2x + 1
v_rcp_f32 v18, v18                                 // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v18, -2.0, v18, 2.0                      //  ( + 1 (fused))
v_mul_f32 v18, v14, v18                            // x * (1 + tanh(...))
v_mul_f32 v14, 0.5, v18                            // 0.5 * x * (1 + tanh(...))
s_setpc_b64 s[38:39]
label_Activation_Relu_VW1:
v_max_f32 v14, v14, 0                              // x = max(0, x)
s_setpc_b64 s[38:39]
label_Activation_Sigmoid_VW1:
v_mul_f32 v14, 0xbfb8aa3b, v14                     //  (fused -1.442695)
v_exp_f32 v14, v14                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v14, 1.0, v14                            // 1 + exp(-x)
v_rcp_f32 v14, v14                                 // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
s_setpc_b64 s[38:39]
label_Activation_Silu_VW1:
v_mul_f32 v18, -1.4426950408889634, v14            //  (fused -1.442695)
v_exp_f32 v18, v18                                 // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v18, 1.0, v18                            // 1 + exp(-x)
v_rcp_f32 v18, v18                                 // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v14, v14, v18                            // x / (1 + exp(-x))
s_setpc_b64 s[38:39]
label_Activation_Clamp_VW1:
v_min_f32 v14, s[sgpractivationBeta], v14          // min(x, beta)
v_max_f32 v14, s[sgpractivationAlpha], v14         // max(alpha, min(x, beta))
s_setpc_b64 s[38:39]
label_KernelEnd:
s_endpgm                                           // Kernel End
label_ASM_End:  /// The end of the kernel
