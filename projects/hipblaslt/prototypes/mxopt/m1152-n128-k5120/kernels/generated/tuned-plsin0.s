
/******************************************/
/* Begin Kernel                           */
/******************************************/
.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.protected Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x32x512_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG16_4_1_WGMXCC1_WQS0
.globl Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x32x512_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG16_4_1_WGMXCC1_WQS0
.p2align 8
.type Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x32x512_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG16_4_1_WGMXCC1_WQS0,@function
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x32x512_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG16_4_1_WGMXCC1_WQS0
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_accum_offset 160 // accvgpr offset
  .amdhsa_next_free_vgpr 168 // vgprs
  .amdhsa_next_free_sgpr 100 // sgprs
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
/* Num VGPR   =160 */
/* Num AccVGPR=8 */
/* Num SGPR   =100 */

/******************************************/
/* Optimizations and Config:              */
/******************************************/
/* ThreadTile= 4 x 2 */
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
  - .name: Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x32x512_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG16_4_1_WGMXCC1_WQS0
    .symbol: 'Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x32x512_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG16_4_1_WGMXCC1_WQS0.kd'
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
    .group_segment_fixed_size:   53248
    .kernarg_segment_align:      8
    .kernarg_segment_size:       264
    .max_flat_workgroup_size:    64
    .private_segment_fixed_size: 0
    .sgpr_count:                 100
    .sgpr_spill_count:           0
    .vgpr_count:                 160
    .vgpr_spill_count:           0
    .wavefront_size:             64
...
.end_amdgpu_metadata
Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_MT16x32x512_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM32_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_2_MXLIBL_MXSFHPS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD4_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL0_PXCCM0_PAP0_PGL0_PGR2_PLR1_PKA1_RAP0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WASG_WG16_4_1_WGMXCC1_WQS0:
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
.set sgprNumWorkGroups0, 10
.set sgprNumWorkGroups1, 11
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
.set sgprScaleStartParityMXSA, 60
.set sgprSwapMXSB, 61
.set sgprSwapMXSA, 62
.set sgprSwapB, 63
.set sgprSwapA, 64
.set sgprLocalWriteBaseAddrMXSB, 65
.set sgprLocalWriteBaseAddrMXSA, 66
.set sgprLocalWriteBaseAddrB, 67
.set sgprLocalWriteBaseAddrA, 68
.set sgprStreamKLocalEnd, 69
.set sgprStreamKLocalStart, 70
.set sgprPersistentIterationEnd, 71
.set sgprPersistentIteration, 72
.set sgprPersistentWorkGroupIndex, 73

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

.set MT0, 16
.set MT1, 32
.set DepthU, 512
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
s_mov_b32 m0, 0xd000                               // LDS clamp at 53248 bytes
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
v_cvt_f64_u32 v[2:3], s79                          // s75 = s[sgprWorkGroup0] / s79
v_rcp_f64 v[2:3], v[2:3]                           // s75 = s[sgprWorkGroup0] / s79
v_cvt_f64_u32 v[4:5], s[sgprWorkGroup0]            // s75 = s[sgprWorkGroup0] / s79
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s75 = s[sgprWorkGroup0] / s79
v_cvt_u32_f64 v2, v[2:3]                           // s75 = s[sgprWorkGroup0] / s79
v_mul_lo_u32 v3, v2, s79                           // s75 = s[sgprWorkGroup0] / s79
v_sub_u32 v4, s[sgprWorkGroup0], v3                // s75 = s[sgprWorkGroup0] / s79
v_cmpx_ge_u32 exec, v4, s79                        // s75 = s[sgprWorkGroup0] / s79
v_add_u32 v2, v2, 1                                // s75 = s[sgprWorkGroup0] / s79
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v3, v2, s79                           // s75 = s[sgprWorkGroup0] / s79
v_sub_u32 v4, s[sgprWorkGroup0], v3                // s75 = s[sgprWorkGroup0] / s79
v_readfirstlane_b32 s75, v2                        // quotient
v_readfirstlane_b32 s76, v4                        // remainder
s_mul_i32 s75, s75, s79
/* temp1 = (wg%CU_Count)//WGMXCC */
s_lshr_b32 s76, s76, s78
/* temp0 = temp0 + temp1 */
s_add_u32 s75, s75, s76
/* temp1 = (wg%WGMXCC) * ((WGs - (WGs//CU_Count) * CU_Count) if (wg > (WGs//CU_Count) * CU_Count) else CU_Count)//WGMXCC */
v_cvt_f64_u32 v[2:3], s79                          // s76 = s59 / s79
v_rcp_f64 v[2:3], v[2:3]                           // s76 = s59 / s79
v_cvt_f64_u32 v[4:5], s59                          // s76 = s59 / s79
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s76 = s59 / s79
v_cvt_u32_f64 v2, v[2:3]                           // s76 = s59 / s79
v_mul_lo_u32 v3, v2, s79                           // s76 = s59 / s79
v_sub_u32 v4, s59, v3                              // s76 = s59 / s79
v_cmpx_ge_u32 exec, v4, s79                        // s76 = s59 / s79
v_add_u32 v2, v2, 1                                // s76 = s59 / s79
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s76, v2                        // quotient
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
s_lshr_b32 s[sgprNumWorkGroups0], s[sgprSizesFree+0], 4 // s[sgprNumWorkGroups0] = s[sgprSizesFree+0] / 16
s_and_b32 s58, 15, s[sgprSizesFree+0]              // s58 = s[sgprSizesFree+0] % 16
s_cmp_gt_u32 s58, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups0], s[sgprNumWorkGroups0], 0 // Increment if remainder > 0
s_lshr_b32 s[sgprNumWorkGroups1], s[sgprSizesFree+1], 5 // s[sgprNumWorkGroups1] = s[sgprSizesFree+1] / 32
s_and_b32 s58, 31, s[sgprSizesFree+1]              // s58 = s[sgprSizesFree+1] % 32
s_cmp_gt_u32 s58, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups1], s[sgprNumWorkGroups1], 0 // Increment if remainder > 0
s_waitcnt lgkmcnt(0)                               // wait for 132/0 bytes of kern args over preload
s_branch label_MultiGemmEnd
label_MultiGemm:

/* Check if custom structure pointer is null */
s_and_b32 s12, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s12, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_IsExternalValid               // branch if ArgType == 2
s_mov_b32 s11, 212                                 // KernArgAddressOffset
s_mul_i32 s80, s56, 4
s_mov_b64 s[74:75], s[sgprKernArgAddress:sgprKernArgAddress+1]
s_branch label_IsExternalValidEnd
label_IsExternalValid:
s_mov_b32 s11, 284
s_mov_b32 s80, 0
s_mov_b64 s[74:75], s[sgprKernArgAddress:sgprKernArgAddress+1]
label_IsExternalValidEnd:
s_cmpk_eq_u32 s56, 1                               // if gemm_count is 1?
s_cbranch_scc1 label_GG_WaveSearch_OneGemm         // one gemm: the scalar path below

/* Grouped Gemm:: wave-parallel search, 64 gemms per chunk, 6 chunks per load */
s_waitcnt lgkmcnt(0)
v_and_b32 v28, 63, v[vgprSerial]                   // lane id
s_mov_b32 s10, 0                                   // first gemm of the load
s_mov_b32 s81, 0                                   // tiles before the chunk
label_GG_WaveSearch_Loop:
v_add_u32 v29, s10, v28                            // gemm index
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s11                         // gemm index * arg stride
v_add_u32 v29, s80, v29                            // + offset of the first gemm
global_load_dwordx4 v[4:7], v29, s[74:75]          // chunk 0: load M, N, B, K
s_add_u32 s78, s10, 64
s_cmp_ge_u32 s78, s56                              // chunk 1 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s10, v28                            // gemm index
v_add_u32 v29, 64, v29
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s11                         // gemm index * arg stride
v_add_u32 v29, s80, v29                            // + offset of the first gemm
global_load_dwordx4 v[8:11], v29, s[74:75]         // chunk 1: load M, N, B, K
s_add_u32 s78, s10, 128
s_cmp_ge_u32 s78, s56                              // chunk 2 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s10, v28                            // gemm index
v_add_u32 v29, 128, v29
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s11                         // gemm index * arg stride
v_add_u32 v29, s80, v29                            // + offset of the first gemm
global_load_dwordx4 v[12:15], v29, s[74:75]        // chunk 2: load M, N, B, K
s_add_u32 s78, s10, 192
s_cmp_ge_u32 s78, s56                              // chunk 3 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s10, v28                            // gemm index
v_add_u32 v29, 192, v29
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s11                         // gemm index * arg stride
v_add_u32 v29, s80, v29                            // + offset of the first gemm
global_load_dwordx4 v[16:19], v29, s[74:75]        // chunk 3: load M, N, B, K
s_add_u32 s78, s10, 256
s_cmp_ge_u32 s78, s56                              // chunk 4 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s10, v28                            // gemm index
v_add_u32 v29, 256, v29
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s11                         // gemm index * arg stride
v_add_u32 v29, s80, v29                            // + offset of the first gemm
global_load_dwordx4 v[20:23], v29, s[74:75]        // chunk 4: load M, N, B, K
s_add_u32 s78, s10, 320
s_cmp_ge_u32 s78, s56                              // chunk 5 past the last gemm?
s_cbranch_scc1 label_GG_WaveSearch_LoadsDone
v_add_u32 v29, s10, v28                            // gemm index
v_add_u32 v29, 320, v29
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_cndmask_b32 v29, 0, v29, s[76:77]                // out-of-range lanes read gemm 0
v_mul_lo_u32 v29, v29, s11                         // gemm index * arg stride
v_add_u32 v29, s80, v29                            // + offset of the first gemm
global_load_dwordx4 v[24:27], v29, s[74:75]        // chunk 5: load M, N, B, K
label_GG_WaveSearch_LoadsDone:
s_waitcnt vmcnt(0)
/* chunk 0 */
v_add_u32 v29, s10, v28                            // gemm index
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v4
v_and_b32 v32, 15, v4
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v5
v_and_b32 v29, 31, v5
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v6                          // * batch
v_cndmask_b32 v30, 0, v30, s[76:77]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s81                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[76:77], 15, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[76:77], 31, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[76:77], 47, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit0
s_mov_b32 s81, s19
s_add_u32 s78, s10, 64
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last0
/* chunk 1 */
v_add_u32 v29, s10, v28                            // gemm index
v_add_u32 v29, 64, v29
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v8
v_and_b32 v32, 15, v8
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v9
v_and_b32 v29, 31, v9
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v10                         // * batch
v_cndmask_b32 v30, 0, v30, s[76:77]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s81                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[76:77], 15, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[76:77], 31, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[76:77], 47, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit1
s_mov_b32 s81, s19
s_add_u32 s78, s10, 128
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last1
/* chunk 2 */
v_add_u32 v29, s10, v28                            // gemm index
v_add_u32 v29, 128, v29
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v12
v_and_b32 v32, 15, v12
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v13
v_and_b32 v29, 31, v13
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v14                         // * batch
v_cndmask_b32 v30, 0, v30, s[76:77]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s81                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[76:77], 15, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[76:77], 31, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[76:77], 47, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit2
s_mov_b32 s81, s19
s_add_u32 s78, s10, 192
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last2
/* chunk 3 */
v_add_u32 v29, s10, v28                            // gemm index
v_add_u32 v29, 192, v29
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v16
v_and_b32 v32, 15, v16
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v17
v_and_b32 v29, 31, v17
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v18                         // * batch
v_cndmask_b32 v30, 0, v30, s[76:77]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s81                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[76:77], 15, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[76:77], 31, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[76:77], 47, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit3
s_mov_b32 s81, s19
s_add_u32 s78, s10, 256
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last3
/* chunk 4 */
v_add_u32 v29, s10, v28                            // gemm index
v_add_u32 v29, 256, v29
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v20
v_and_b32 v32, 15, v20
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v21
v_and_b32 v29, 31, v21
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v22                         // * batch
v_cndmask_b32 v30, 0, v30, s[76:77]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s81                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[76:77], 15, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[76:77], 31, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[76:77], 47, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit4
s_mov_b32 s81, s19
s_add_u32 s78, s10, 320
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last4
/* chunk 5 */
v_add_u32 v29, s10, v28                            // gemm index
v_add_u32 v29, 320, v29
v_cmp_gt_u32 s[76:77], s56, v29                    // index < gemm count
v_lshrrev_b32 v30, 4, v24
v_and_b32 v32, 15, v24
v_cmp_lt_u32 vcc, 0, v32
v_addc_co_u32 v30, vcc, v30, 0, vcc                // ceil(size / MT)
v_lshrrev_b32 v32, 5, v25
v_and_b32 v29, 31, v25
v_cmp_lt_u32 vcc, 0, v29
v_addc_co_u32 v32, vcc, v32, 0, vcc                // ceil(size / MT)
v_mul_lo_u32 v30, v30, v32
v_mul_lo_u32 v30, v30, v26                         // * batch
v_cndmask_b32 v30, 0, v30, s[76:77]                // out-of-range lanes own no tiles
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
s_add_u32 s16, s16, s81
s_add_u32 s17, s17, s16                            // tiles through row 1
s_add_u32 s18, s18, s17                            // tiles through row 2
s_add_u32 s19, s19, s18                            // tiles through row 3
v_mov_b32 v29, s81                                 // tiles before this lane's row
v_mov_b32 v32, s16
v_cmp_lt_u32 s[76:77], 15, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s17
v_cmp_lt_u32 s[76:77], 31, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_mov_b32 v32, s18
v_cmp_lt_u32 s[76:77], 47, v28
v_cndmask_b32 v29, v29, v32, s[76:77]
v_add_u32 v31, v31, v29                            // inclusive tile prefix
v_cmp_lt_u32 s[76:77], s[sgprWorkGroup0], v31      // wg < prefix
s_or_b32 s78, s76, s77
s_cbranch_scc1 label_GG_WaveSearch_Hit5
s_mov_b32 s81, s19
s_add_u32 s78, s10, 384
s_cmp_ge_u32 s78, s56                              // last chunk?
s_cbranch_scc1 label_GG_WaveSearch_Last5
s_add_u32 s10, s10, 384
s_branch label_GG_WaveSearch_Loop
label_GG_WaveSearch_Last0:
s_sub_u32 s79, s56, 1
s_sub_u32 s79, s79, s10                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select0
label_GG_WaveSearch_Hit0:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select0:
v_readlane_b32 s16, v4, s79
v_readlane_b32 s17, v5, s79
v_readlane_b32 s18, v6, s79
v_readlane_b32 s19, v7, s79
v_readlane_b32 s78, v30, s79                       // tiles of the gemm
v_readlane_b32 s81, v31, s79                       // inclusive tile prefix
s_add_u32 s10, s10, s79
s_add_u32 s10, s10, 1                              // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last1:
s_sub_u32 s79, s56, 65
s_sub_u32 s79, s79, s10                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select1
label_GG_WaveSearch_Hit1:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select1:
v_readlane_b32 s16, v8, s79
v_readlane_b32 s17, v9, s79
v_readlane_b32 s18, v10, s79
v_readlane_b32 s19, v11, s79
v_readlane_b32 s78, v30, s79                       // tiles of the gemm
v_readlane_b32 s81, v31, s79                       // inclusive tile prefix
s_add_u32 s10, s10, s79
s_add_u32 s10, s10, 65                             // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last2:
s_sub_u32 s79, s56, 129
s_sub_u32 s79, s79, s10                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select2
label_GG_WaveSearch_Hit2:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select2:
v_readlane_b32 s16, v12, s79
v_readlane_b32 s17, v13, s79
v_readlane_b32 s18, v14, s79
v_readlane_b32 s19, v15, s79
v_readlane_b32 s78, v30, s79                       // tiles of the gemm
v_readlane_b32 s81, v31, s79                       // inclusive tile prefix
s_add_u32 s10, s10, s79
s_add_u32 s10, s10, 129                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last3:
s_sub_u32 s79, s56, 193
s_sub_u32 s79, s79, s10                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select3
label_GG_WaveSearch_Hit3:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select3:
v_readlane_b32 s16, v16, s79
v_readlane_b32 s17, v17, s79
v_readlane_b32 s18, v18, s79
v_readlane_b32 s19, v19, s79
v_readlane_b32 s78, v30, s79                       // tiles of the gemm
v_readlane_b32 s81, v31, s79                       // inclusive tile prefix
s_add_u32 s10, s10, s79
s_add_u32 s10, s10, 193                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last4:
s_sub_u32 s79, s56, 257
s_sub_u32 s79, s79, s10                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select4
label_GG_WaveSearch_Hit4:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select4:
v_readlane_b32 s16, v20, s79
v_readlane_b32 s17, v21, s79
v_readlane_b32 s18, v22, s79
v_readlane_b32 s19, v23, s79
v_readlane_b32 s78, v30, s79                       // tiles of the gemm
v_readlane_b32 s81, v31, s79                       // inclusive tile prefix
s_add_u32 s10, s10, s79
s_add_u32 s10, s10, 257                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_Last5:
s_sub_u32 s79, s56, 321
s_sub_u32 s79, s79, s10                            // past the last tile: last gemm
s_branch label_GG_WaveSearch_Select5
label_GG_WaveSearch_Hit5:
s_ff1_i32_b32 s78, s77                             // ff1(cmp_hi)
s_add_u32 s78, s78, 32
s_ff1_i32_b32 s79, s76                             // ff1(cmp_lo)
s_cmp_eq_i32 s79, -1
s_cselect_b32 s79, s78, s79
label_GG_WaveSearch_Select5:
v_readlane_b32 s16, v24, s79
v_readlane_b32 s17, v25, s79
v_readlane_b32 s18, v26, s79
v_readlane_b32 s19, v27, s79
v_readlane_b32 s78, v30, s79                       // tiles of the gemm
v_readlane_b32 s81, v31, s79                       // inclusive tile prefix
s_add_u32 s10, s10, s79
s_add_u32 s10, s10, 321                            // gemm index + 1
s_nop 4
s_branch label_FOUND
label_GG_WaveSearch_OneGemm:

/* Grouped Gemm:: prefetch 1 arg load */
s_mov_b32 s10, 1
s_mov_b32 s81, 0
s_load_dwordx4 s[16:19], s[74:75], s80

/* Grouped Gemm:: noLoadLoop */
label_wgTable_noLoadLoop:
s_waitcnt lgkmcnt(0)
s_lshr_b32 s78, s16, 4                             // s78 = s16 / 16
s_and_b32 s76, 15, s16                             // s76 = s16 % 16
s_addc_u32 s78, s78, 0
s_lshr_b32 s79, s17, 5                             // s79 = s17 / 32
s_and_b32 s76, 31, s17                             // s76 = s17 % 32
s_addc_u32 s79, s79, 0
s_mul_i32 s78, s78, s79
s_mul_i32 s78, s78, s18
s_add_u32 s81, s81, s78

/* Grouped Gemm:: gemmIndex found */
label_FOUND:
s_sub_u32 s75, s10, 1
s_sub_u32 s74, s81, s78
s_sub_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s74
/* Check if custom structure pointer is null */
s_and_b32 s12, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s12, 2                                // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalStruct            // branch if ArgType == 2

/* Grouped Gemm: offset argument address to gemm */
/* Grouped Gemm: offset address from wg_table_start to args_start */
s_lshl2_add_u32 s[sgprKernArgAddress], s56, s[sgprKernArgAddress]
s_addc_u32 s[sgprKernArgAddress+1], s[sgprKernArgAddress+1], 0
/* Grouped Gemm: offset address from args_start to gemm_start */
s_mul_i32 s75, s75, 212                            // KernArgAddressOffset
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
s_lshr_b32 s[sgprNumWorkGroups0], s[sgprSizesFree+0], 4 // s[sgprNumWorkGroups0] = s[sgprSizesFree+0] / 16
s_and_b32 s58, 15, s[sgprSizesFree+0]              // s58 = s[sgprSizesFree+0] % 16
s_cmp_gt_u32 s58, 0                                // Check if remainder > 0
s_addc_u32 s[sgprNumWorkGroups0], s[sgprNumWorkGroups0], 0 // Increment if remainder > 0
s_lshr_b32 s[sgprNumWorkGroups1], s[sgprSizesFree+1], 5 // s[sgprNumWorkGroups1] = s[sgprSizesFree+1] / 32
s_and_b32 s58, 31, s[sgprSizesFree+1]              // s58 = s[sgprSizesFree+1] % 32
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
.set sgprSrdA, 12
.set sgprSrdB, 76
.set sgprSrdMXSA, 80
.set sgprSrdMXSB, 84

/* Short circuit condition if Alpha == 0, then sumDims=0 */
v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0                // s[Alpha] == 0.0f ?
s_cbranch_vccz label_AlphaNonZero                  // branch if s[Alpha] != 0
s_mov_b32 s[sgprSizesSum+0], 0                     // Set summation dim=0 if Alpha == 0
label_AlphaNonZero:
s_mov_b32 s[sgprPersistentWorkGroupIndex], s[sgprWorkGroup0] // Save mapped persistent rank
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_SK_SplitInit                  // Jump to single kernel init
v_cvt_f32_u32 v1, s[sgprskTiles]                   // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_rcp_iflag_f32 v1, v1                             // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_mul_lo_u32 v2, v1, s[sgprskTiles]                // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprPersistentWorkGroupIndex], v1 // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_mul_lo_u32 v2, v1, s[sgprskTiles]                // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_sub_u32 v2, s[sgprPersistentWorkGroupIndex], v2  // TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile
v_cmpx_ge_u32 exec, v2, s[sgprskTiles]             // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprskTiles]                   // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprskTiles]             // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprskTiles]                   // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s12, v1                        // quotient
v_readfirstlane_b32 s13, v2                        // remainder
s_mul_i32 s14, s[sgprskTiles], s[sgprSKItersPerWG]
s_sub_u32 s14, s[sgprItersPerTile], s14            // extraIters = itersPerTile - SkSplit * skItersPerWG
s_mul_i32 s[sgprPersistentIteration], s13, s[sgprSKItersPerWG] // StreamK starting iteration (case: after extra iters)
s_cmp_lt_u32 s13, s14                              // Check if WG gets an extra iteration
s_cbranch_scc1 label_SK_HasExtra                   // Has extra iter
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s14 // This WG does not have an extra iteration
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s[sgprSKItersPerWG] // StreamK ending iteration (case: after extra iters)
s_branch label_SK_DoneExtra                        // Done init for parallel reduction
label_SK_HasExtra:
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s13 // This WG has an extra iteration
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s[sgprSKItersPerWG] // StreamK ending iteration (case: after extra iters)
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], 1 // StreamK ending iteration (case: after extra iters)
label_SK_DoneExtra:
s_mul_i32 s12, s12, s[sgprItersPerTile]            // Tile offset = tilesIdx * itersPerTile
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s12 // Offset to correct tile
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s12 // Offset to correct tile
s_mov_b32 s[sgprSkPartialIdx], s13                 // Save partial idx for SrdD calculation
s_branch label_SK_InitDone                         // Done init for parallel reduction
label_SK_SplitInit:
s_mul_i32 s[sgprPersistentIteration], s[sgprPersistentWorkGroupIndex], s[sgprItersPerTile] // DP starting iteration (case: DP work to do)
s_mul_i32 s12, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1] // totalTiles = nwg0 * nwg1
s_mul_i32 s12, s12, s[sgprSizesFree+2]             // totalTiles *= batch dim 0
s_mul_i32 s12, s12, s[sgprItersPerTile]            // totalIters = totalTiles * itersPerTile
s_mov_b32 s[sgprPersistentIterationEnd], s12       // DP ending iteration (case: only DP work to do)
s_mul_i32 s12, s[sgprskTiles], s[sgprItersPerTile] // Total SK iters
s_cmp_lt_u32 s12, s[sgprPersistentIterationEnd]    // Check if there are DP tiles to do
s_cbranch_scc1 label_SK_InitDone                   // Done init
s_mul_i32 s12, s[sgprskTiles], s[sgprItersPerTile]
s_mul_i32 s13, s[sgprSKItersPerWG], s[sgprskGrid]
s_sub_u32 s12, s12, s13                            // skTiles * ItersPerTile - SKItersPerWG * skGrid
s_bitcmp1_b32 s[sgprMagicShiftItersPerTile], 29    // USO on? (bit 29 of MagicShiftItersPerTile); off -> historical global first-E mapping
s_cbranch_scc0 label_SK_GlobalExtraIters           // USO off -> historical global mapping
s_cmp_eq_u32 s[sgprskTiles], 0                     // skTiles == 0?
s_cbranch_scc1 label_SK_AssignNoTiles              // no SK tiles -> global mapping
v_cvt_f32_u32 v1, s[sgprskTiles]                   // F = skGrid / skTiles, rem = skGrid % skTiles
v_rcp_iflag_f32 v1, v1                             // F = skGrid / skTiles, rem = skGrid % skTiles
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // F = skGrid / skTiles, rem = skGrid % skTiles
v_mul_lo_u32 v2, v1, s[sgprskTiles]                // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprskGrid], v1                 // F = skGrid / skTiles, rem = skGrid % skTiles
v_mul_lo_u32 v2, v1, s[sgprskTiles]                // F = skGrid / skTiles, rem = skGrid % skTiles
v_sub_u32 v2, s[sgprskGrid], v2                    // F = skGrid / skTiles, rem = skGrid % skTiles
v_cmpx_ge_u32 exec, v2, s[sgprskTiles]             // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprskTiles]                   // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprskTiles]             // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprskTiles]                   // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s13, v1                        // quotient
v_readfirstlane_b32 s14, v2                        // remainder
s_cmp_eq_u32 s14, 0                                // skGrid % skTiles == 0?
s_cbranch_scc1 label_SK_PerTileExtraIters          // all-partial -> per-tile extras
s_branch label_SK_GlobalExtraIters                 // ragged -> global mapping
label_SK_AssignNoTiles:
label_SK_GlobalExtraIters:
s_mul_i32 s[sgprPersistentIteration], s[sgprPersistentWorkGroupIndex], s[sgprSKItersPerWG] // StreamK starting iteration (case: after extra iters)
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s12 // Add extra iters
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s[sgprSKItersPerWG] // StreamK ending iteration (case: after extra iters)
s_add_u32 s14, s[sgprSKItersPerWG], 1              // Spread out extra iterations
s_mul_i32 s13, s[sgprPersistentWorkGroupIndex], s14 // StreamK starting iteration (case: before extra iters)
s_add_u32 s14, s13, s14                            // StreamK ending iteration (case: before extra iters)
s_cmp_lt_u32 s[sgprPersistentWorkGroupIndex], s12  // Check if lane gets an extra iteration
s_cselect_b32 s[sgprPersistentIteration], s13, s[sgprPersistentIteration] // Set start iter
s_cselect_b32 s[sgprPersistentIterationEnd], s14, s[sgprPersistentIterationEnd] // Set end iter
s_branch label_SK_AssignItersDone                  // skip per-tile path
label_SK_PerTileExtraIters:
s_mov_b32 s12, s13                                 // F = skGrid / skTiles
v_cvt_f32_u32 v1, s12                              // q = w/F, s = w%F
v_rcp_iflag_f32 v1, v1                             // q = w/F, s = w%F
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // q = w/F, s = w%F
v_mul_lo_u32 v2, v1, s12                           // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprPersistentWorkGroupIndex], v1 // q = w/F, s = w%F
v_mul_lo_u32 v2, v1, s12                           // q = w/F, s = w%F
v_sub_u32 v2, s[sgprPersistentWorkGroupIndex], v2  // q = w/F, s = w%F
v_cmpx_ge_u32 exec, v2, s12                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s12                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s12                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s12                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s13, v1                        // quotient
v_readfirstlane_b32 s14, v2                        // remainder
s_mul_i32 s[sgprPersistentIteration], s13, s[sgprItersPerTile] // q * ItersPerTile
s_mul_i32 s13, s14, s[sgprSKItersPerWG]            // s * SKItersPerWG
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s13 // q*I + s*W
s_mul_i32 s13, s12, s[sgprSKItersPerWG]            // F * SKItersPerWG
s_sub_u32 s13, s[sgprItersPerTile], s13            // remI = ItersPerTile - F*SKItersPerWG
s_min_u32 s12, s14, s13                            // min(s, remI)
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s12 // start = q*I + s*W + min(s, remI)
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s[sgprSKItersPerWG] // start + SKItersPerWG
s_cmp_lt_u32 s14, s13                              // s < remI?
s_cselect_b32 s12, 1, 0                            // extra iter within tile
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s12 // end = start + W + (s < remI)
label_SK_AssignItersDone:
s_mul_i32 s12, s[sgprskTiles], s[sgprItersPerTile] // Total SK iters
s_min_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s12 // Cap ending iter at total SK iters
label_SK_InitDone:
s_mul_i32 s12, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1] // totalTiles = nwg0 * nwg1
s_mul_i32 s12, s12, s[sgprSizesFree+2]             // totalTiles *= batch dim 0
s_mul_i32 s12, s12, s[sgprItersPerTile]            // totalIters = totalTiles * itersPerTile
s_cmp_lt_u32 s[sgprPersistentIteration], s12       // Make sure there's work to do
s_cbranch_scc1 label_NoBranch_0                    // Only branch on scc0
s_getpc_b64 s[12:13]                               // addr of next instr
s_add_i32 s14, label_KernelEnd, 4                  // target branch offset
s_add_u32 s12, s12, s14                            // add target branch offset
s_addc_u32 s13, s13, 0                             // add high and carry
s_setpc_b64 s[12:13]                               // branch to label_KernelEnd
label_NoBranch_0:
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
s_mul_hi_u32 s13, s[sgprPersistentIteration], s[sgprMagicNumberItersPerTile] // s_magic mul, div alg 2
s_lshr_b32 s14, s[sgprMagicShiftItersPerTile], 31  // tmpS = extract abit
s_mul_i32 s12, s[sgprPersistentIteration], s14     // s_magic mul, div alg 2
s_add_u32 s12, s12, s13
s_and_b32 s14, s[sgprMagicShiftItersPerTile], 2147483647 // tmpS = remove abit to final shift
s_lshr_b32 s12, s12, s14                           // sMagicDiv Alg 2
s_mul_i32 s13, s12, s[sgprItersPerTile]            // Tile start iteration
s_add_u32 s14, s13, s[sgprItersPerTile]            // Tile end iteration
s_sub_u32 s[sgprStreamKLocalStart], s[sgprPersistentIteration], s13 // Local iteration start
s_min_u32 s[sgprStreamKLocalEnd], s[sgprPersistentIterationEnd], s14 // 1. (Local) iteration end (SK tile)
s_sub_u32 s[sgprStreamKLocalEnd], s[sgprStreamKLocalEnd], s13 // 2. Local iteration end (SK tile)
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_SK_SplitUpdate                // Jump to single kernel update
s_mov_b32 s13, s[sgprPersistentIterationEnd]       // Parallel reduction, work contained to single partial tile
s_branch label_SK_UpdateDone                       // Done update for parallel reduction
label_SK_SplitUpdate:
s_mul_i32 s15, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1] // totalTiles = nwg0 * nwg1
s_mul_i32 s15, s15, s[sgprSizesFree+2]             // totalTiles *= batch dim 0
s_sub_u32 s15, s15, s[sgprskTiles]                 // dpTiles = totalTiles - skTiles
s_mul_i32 s15, s15, s[sgprItersPerTile]            // dpSectionSize = dpTiles * ItersPerTile
s_mul_i32 s13, s[sgprskGrid], s[sgprItersPerTile]  // DP iterations shift
s_add_u32 s13, s13, s[sgprPersistentIteration]     // Add DP shift
s_cmp_lt_u32 s13, s15                              // Check if still in DP section
s_cbranch_scc1 label_SK_UpdateDone                 // Done update
s_mov_b32 s13, s14                                 // SK iterations shift
s_cmp_le_u32 s15, s[sgprPersistentIteration]       // Check if continuing in SK section
s_cbranch_scc1 label_SK_UpdateDone                 // Done update
s_mov_b32 s56, s15                                 // park dpSectionSize
s_mov_b32 s57, s12                                 // park current tile idx
s_mul_i32 s12, s[sgprskTiles], s[sgprItersPerTile]
s_mul_i32 s13, s[sgprSKItersPerWG], s[sgprskGrid]
s_sub_u32 s12, s12, s13                            // skTiles * ItersPerTile - SKItersPerWG * skGrid
s_bitcmp1_b32 s[sgprMagicShiftItersPerTile], 29    // USO on? (bit 29 of MagicShiftItersPerTile); off -> historical global first-E mapping
s_cbranch_scc0 label_SK_GlobalExtraIters_1         // USO off -> historical global mapping
s_cmp_eq_u32 s[sgprskTiles], 0                     // skTiles == 0?
s_cbranch_scc1 label_SK_AssignNoTiles_1            // no SK tiles -> global mapping
v_cvt_f32_u32 v1, s[sgprskTiles]                   // F = skGrid / skTiles, rem = skGrid % skTiles
v_rcp_iflag_f32 v1, v1                             // F = skGrid / skTiles, rem = skGrid % skTiles
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // F = skGrid / skTiles, rem = skGrid % skTiles
v_mul_lo_u32 v2, v1, s[sgprskTiles]                // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprskGrid], v1                 // F = skGrid / skTiles, rem = skGrid % skTiles
v_mul_lo_u32 v2, v1, s[sgprskTiles]                // F = skGrid / skTiles, rem = skGrid % skTiles
v_sub_u32 v2, s[sgprskGrid], v2                    // F = skGrid / skTiles, rem = skGrid % skTiles
v_cmpx_ge_u32 exec, v2, s[sgprskTiles]             // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprskTiles]                   // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprskTiles]             // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprskTiles]                   // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s13, v1                        // quotient
v_readfirstlane_b32 s14, v2                        // remainder
s_cmp_eq_u32 s14, 0                                // skGrid % skTiles == 0?
s_cbranch_scc1 label_SK_PerTileExtraIters_1        // all-partial -> per-tile extras
s_branch label_SK_GlobalExtraIters_1               // ragged -> global mapping
label_SK_AssignNoTiles_1:
label_SK_GlobalExtraIters_1:
s_mul_i32 s[sgprPersistentIteration], s[sgprPersistentWorkGroupIndex], s[sgprSKItersPerWG] // StreamK starting iteration (case: after extra iters)
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s12 // Add extra iters
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s[sgprSKItersPerWG] // StreamK ending iteration (case: after extra iters)
s_add_u32 s14, s[sgprSKItersPerWG], 1              // Spread out extra iterations
s_mul_i32 s13, s[sgprPersistentWorkGroupIndex], s14 // StreamK starting iteration (case: before extra iters)
s_add_u32 s14, s13, s14                            // StreamK ending iteration (case: before extra iters)
s_cmp_lt_u32 s[sgprPersistentWorkGroupIndex], s12  // Check if lane gets an extra iteration
s_cselect_b32 s[sgprPersistentIteration], s13, s[sgprPersistentIteration] // Set start iter
s_cselect_b32 s[sgprPersistentIterationEnd], s14, s[sgprPersistentIterationEnd] // Set end iter
s_branch label_SK_AssignItersDone_1                // skip per-tile path
label_SK_PerTileExtraIters_1:
s_mov_b32 s12, s13                                 // F = skGrid / skTiles
v_cvt_f32_u32 v1, s12                              // q = w/F, s = w%F
v_rcp_iflag_f32 v1, v1                             // q = w/F, s = w%F
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // q = w/F, s = w%F
v_mul_lo_u32 v2, v1, s12                           // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s[sgprPersistentWorkGroupIndex], v1 // q = w/F, s = w%F
v_mul_lo_u32 v2, v1, s12                           // q = w/F, s = w%F
v_sub_u32 v2, s[sgprPersistentWorkGroupIndex], v2  // q = w/F, s = w%F
v_cmpx_ge_u32 exec, v2, s12                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s12                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s12                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s12                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s13, v1                        // quotient
v_readfirstlane_b32 s14, v2                        // remainder
s_mul_i32 s[sgprPersistentIteration], s13, s[sgprItersPerTile] // q * ItersPerTile
s_mul_i32 s13, s14, s[sgprSKItersPerWG]            // s * SKItersPerWG
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s13 // q*I + s*W
s_mul_i32 s13, s12, s[sgprSKItersPerWG]            // F * SKItersPerWG
s_sub_u32 s13, s[sgprItersPerTile], s13            // remI = ItersPerTile - F*SKItersPerWG
s_min_u32 s12, s14, s13                            // min(s, remI)
s_add_u32 s[sgprPersistentIteration], s[sgprPersistentIteration], s12 // start = q*I + s*W + min(s, remI)
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIteration], s[sgprSKItersPerWG] // start + SKItersPerWG
s_cmp_lt_u32 s14, s13                              // s < remI?
s_cselect_b32 s12, 1, 0                            // extra iter within tile
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s12 // end = start + W + (s < remI)
label_SK_AssignItersDone_1:
s_mov_b32 s12, s57                                 // restore current tile idx
s_add_u32 s13, s[sgprPersistentIteration], s56     // Offset to start of SK section
s_add_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s56 // Offset to start of SK section
s_mul_i32 s56, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1] // totalTiles = nwg0 * nwg1
s_mul_i32 s56, s56, s[sgprSizesFree+2]             // totalTiles *= batch dim 0
s_mul_i32 s56, s56, s[sgprItersPerTile]            // totalIters = totalTiles * itersPerTile
s_min_u32 s[sgprPersistentIterationEnd], s[sgprPersistentIterationEnd], s56 // Cap ending iter at total SK iters
s_cmp_lt_u32 s[sgprPersistentIteration], s56       // Make sure there's work to do
s_cbranch_scc1 label_NoBranch_2                    // Only branch on scc0
s_getpc_b64 s[56:57]                               // addr of next instr
s_add_i32 s58, label_KernelEnd, 4                  // target branch offset
s_add_u32 s56, s56, s58                            // add target branch offset
s_addc_u32 s57, s57, 0                             // add high and carry
s_setpc_b64 s[56:57]                               // branch to label_KernelEnd
label_NoBranch_2:
label_SK_UpdateDone:
s_mov_b32 s[sgprPersistentIteration], s13          // Store current iteration
/* Map persistent tile index to wg0/1/2 */
s_mul_i32 s13, s[sgprNumWorkGroups0], s[sgprNumWorkGroups1] // Total tiles
v_cvt_f32_u32 v1, s13                              // TileID // nWG0*nWG1
v_rcp_iflag_f32 v1, v1                             // TileID // nWG0*nWG1
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // TileID // nWG0*nWG1
v_mul_lo_u32 v2, v1, s13                           // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s12, v1                           // TileID // nWG0*nWG1
v_mul_lo_u32 v2, v1, s13                           // TileID // nWG0*nWG1
v_sub_u32 v2, s12, v2                              // TileID // nWG0*nWG1
v_cmpx_ge_u32 exec, v2, s13                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s13                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s13                        // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s13                              // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s[sgprWorkGroup2], v1          // quotient
v_readfirstlane_b32 s14, v2                        // remainder
v_cvt_f32_u32 v1, s[sgprNumWorkGroups0]            // TileID // nWG0
v_rcp_iflag_f32 v1, v1                             // TileID // nWG0
v_mov_b32 v2, 0x4f7ffffe                           // 2^32 - 512
v_mul_f32 v1, v2, v1                               // 2^32 / divisor
v_cvt_u32_f32 v1, v1                               // TileID // nWG0
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups0]         // refine 2^32 / divisor
v_sub_u32 v2, 0, v2                                // refine 2^32 / divisor
v_mul_hi_u32 v2, v1, v2                            // refine 2^32 / divisor
v_add_u32 v1, v1, v2                               // refine 2^32 / divisor
v_mul_hi_u32 v1, s14, v1                           // TileID // nWG0
v_mul_lo_u32 v2, v1, s[sgprNumWorkGroups0]         // TileID // nWG0
v_sub_u32 v2, s14, v2                              // TileID // nWG0
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v2, s[sgprNumWorkGroups0]      // remainder >= divisor?
v_add_u32 v1, 1, v1                                // quotient + 1
v_sub_u32 v2, v2, s[sgprNumWorkGroups0]            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s[sgprWorkGroup1], v1          // quotient
v_readfirstlane_b32 s[sgprWorkGroup0], v2          // remainder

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
s_mov_b32 s[sgprStreamKLocalEnd], s[sgprItersPerTile] // Skip iterations
label_SKAlphaCheck:
/* WGM Calculation */
s_mov_b32 s12, s[sgprWGM]                          // Restore WGM
s_sext_i32_i16 s12, s12                            // Restore WGM
s_cmp_gt_i32 s12, 1                                // WGM > 1 ?
s_cbranch_scc1 label_WGMPositive                   // branch if WGM > 1
s_cmp_ge_i32 s12, 0                                // WGM >= 0 ?
s_cbranch_scc1 label_WGM                           // branch if WGM >= 0
s_abs_i32 s12, s12                                 // abs(WGM)
v_cvt_f64_u32 v[2:3], s12                          // s13 = s[sgprWorkGroup0] / s12
v_rcp_f64 v[2:3], v[2:3]                           // s13 = s[sgprWorkGroup0] / s12
v_cvt_f64_u32 v[4:5], s[sgprWorkGroup0]            // s13 = s[sgprWorkGroup0] / s12
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s13 = s[sgprWorkGroup0] / s12
v_cvt_u32_f64 v2, v[2:3]                           // s13 = s[sgprWorkGroup0] / s12
v_mul_lo_u32 v3, v2, s12                           // s13 = s[sgprWorkGroup0] / s12
v_sub_u32 v4, s[sgprWorkGroup0], v3                // s13 = s[sgprWorkGroup0] / s12
v_cmpx_ge_u32 exec, v4, s12                        // s13 = s[sgprWorkGroup0] / s12
v_add_u32 v2, v2, 1                                // s13 = s[sgprWorkGroup0] / s12
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s13, v2                        // quotient
s_mul_i32 s56, s13, s12                            // quotient * non-magic divisor
s_sub_u32 s56, s[sgprWorkGroup0], s56              // WorkGroup0=remainder
s_mul_i32 s56, s56, s[sgprNumWorkGroups1]          // (wg1 % WGM)*NumWorkGroups1
s_add_u32 s56, s56, s[sgprWorkGroup1]              // wgSerial = wg0 + (wg1 % WGM)*NumWorkGroups1
v_cvt_f64_u32 v[2:3], s12                          // s14 = s[sgprNumWorkGroups0] / s12
v_rcp_f64 v[2:3], v[2:3]                           // s14 = s[sgprNumWorkGroups0] / s12
v_cvt_f64_u32 v[4:5], s[sgprNumWorkGroups0]        // s14 = s[sgprNumWorkGroups0] / s12
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s14 = s[sgprNumWorkGroups0] / s12
v_cvt_u32_f64 v2, v[2:3]                           // s14 = s[sgprNumWorkGroups0] / s12
v_mul_lo_u32 v3, v2, s12                           // s14 = s[sgprNumWorkGroups0] / s12
v_sub_u32 v4, s[sgprNumWorkGroups0], v3            // s14 = s[sgprNumWorkGroups0] / s12
v_cmpx_ge_u32 exec, v4, s12                        // s14 = s[sgprNumWorkGroups0] / s12
v_add_u32 v2, v2, 1                                // s14 = s[sgprNumWorkGroups0] / s12
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s14, v2                        // quotient
s_mul_i32 s15, s12, s14                            // quotient * non-magic divisor
s_sub_u32 s15, s[sgprNumWorkGroups0], s15          // NumWorkGroups0=remainder
s_cmp_eq_u32 s15, 0                                // remainder == 0 ?
s_cmov_b32 s15, s12                                // remainder = WGM if remainder == 0
s_cmp_ge_u32 s13, s14                              // blockId >= numFullBlocks ?
s_cselect_b32 s14, s15, s12
v_cvt_f64_u32 v[2:3], s14                          // s[sgprWorkGroup1] = s56 / s14
v_rcp_f64 v[2:3], v[2:3]                           // s[sgprWorkGroup1] = s56 / s14
v_cvt_f64_u32 v[4:5], s56                          // s[sgprWorkGroup1] = s56 / s14
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s[sgprWorkGroup1] = s56 / s14
v_cvt_u32_f64 v2, v[2:3]                           // s[sgprWorkGroup1] = s56 / s14
v_mul_lo_u32 v3, v2, s14                           // s[sgprWorkGroup1] = s56 / s14
v_sub_u32 v4, s56, v3                              // s[sgprWorkGroup1] = s56 / s14
v_cmpx_ge_u32 exec, v4, s14                        // s[sgprWorkGroup1] = s56 / s14
v_add_u32 v2, v2, 1                                // s[sgprWorkGroup1] = s56 / s14
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v3, v2, s14                           // s[sgprWorkGroup1] = s56 / s14
v_sub_u32 v4, s56, v3                              // s[sgprWorkGroup1] = s56 / s14
v_readfirstlane_b32 s[sgprWorkGroup1], v2          // quotient
v_readfirstlane_b32 s[sgprWorkGroup0], v4          // remainder
s_mul_i32 s[sgprWorkGroup0], s[sgprWorkGroup1], s14 // quotient * non-magic divisor
s_sub_u32 s[sgprWorkGroup0], s56, s[sgprWorkGroup0] // WorkGroup0=remainder
s_mul_i32 s13, s13, s12                            // blockId * WGM
s_add_u32 s[sgprWorkGroup0], s[sgprWorkGroup0], s13 // wg1 += blockId * WGM
s_branch label_WGM
label_WGMPositive:
s_mov_b32 s12, s12                                 // WGM
v_cvt_f64_u32 v[2:3], s12                          // s13 = s[sgprWorkGroup1] / s12
v_rcp_f64 v[2:3], v[2:3]                           // s13 = s[sgprWorkGroup1] / s12
v_cvt_f64_u32 v[4:5], s[sgprWorkGroup1]            // s13 = s[sgprWorkGroup1] / s12
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s13 = s[sgprWorkGroup1] / s12
v_cvt_u32_f64 v2, v[2:3]                           // s13 = s[sgprWorkGroup1] / s12
v_mul_lo_u32 v3, v2, s12                           // s13 = s[sgprWorkGroup1] / s12
v_sub_u32 v4, s[sgprWorkGroup1], v3                // s13 = s[sgprWorkGroup1] / s12
v_cmpx_ge_u32 exec, v4, s12                        // s13 = s[sgprWorkGroup1] / s12
v_add_u32 v2, v2, 1                                // s13 = s[sgprWorkGroup1] / s12
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s13, v2                        // quotient
s_mul_i32 s56, s13, s12                            // quotient * non-magic divisor
s_sub_u32 s56, s[sgprWorkGroup1], s56              // WorkGroup1=remainder
s_mul_i32 s56, s56, s[sgprNumWorkGroups0]          // (wg1 % WGM)*NumWorkGroups0
s_add_u32 s56, s56, s[sgprWorkGroup0]              // wgSerial = wg0 + (wg1 % WGM)*NumWorkGroups0
v_cvt_f64_u32 v[2:3], s12                          // s14 = s[sgprNumWorkGroups1] / s12
v_rcp_f64 v[2:3], v[2:3]                           // s14 = s[sgprNumWorkGroups1] / s12
v_cvt_f64_u32 v[4:5], s[sgprNumWorkGroups1]        // s14 = s[sgprNumWorkGroups1] / s12
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s14 = s[sgprNumWorkGroups1] / s12
v_cvt_u32_f64 v2, v[2:3]                           // s14 = s[sgprNumWorkGroups1] / s12
v_mul_lo_u32 v3, v2, s12                           // s14 = s[sgprNumWorkGroups1] / s12
v_sub_u32 v4, s[sgprNumWorkGroups1], v3            // s14 = s[sgprNumWorkGroups1] / s12
v_cmpx_ge_u32 exec, v4, s12                        // s14 = s[sgprNumWorkGroups1] / s12
v_add_u32 v2, v2, 1                                // s14 = s[sgprNumWorkGroups1] / s12
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s14, v2                        // quotient
s_mul_i32 s15, s12, s14                            // quotient * non-magic divisor
s_sub_u32 s15, s[sgprNumWorkGroups1], s15          // NumWorkGroups1=remainder
s_cmp_eq_u32 s15, 0                                // remainder == 0 ?
s_cmov_b32 s15, s12                                // remainder = WGM if remainder == 0
s_cmp_ge_u32 s13, s14                              // blockId >= numFullBlocks ?
s_cselect_b32 s14, s15, s12
v_cvt_f64_u32 v[2:3], s14                          // s[sgprWorkGroup0] = s56 / s14
v_rcp_f64 v[2:3], v[2:3]                           // s[sgprWorkGroup0] = s56 / s14
v_cvt_f64_u32 v[4:5], s56                          // s[sgprWorkGroup0] = s56 / s14
v_mul_f64 v[2:3], v[2:3], v[4:5]                   // s[sgprWorkGroup0] = s56 / s14
v_cvt_u32_f64 v2, v[2:3]                           // s[sgprWorkGroup0] = s56 / s14
v_mul_lo_u32 v3, v2, s14                           // s[sgprWorkGroup0] = s56 / s14
v_sub_u32 v4, s56, v3                              // s[sgprWorkGroup0] = s56 / s14
v_cmpx_ge_u32 exec, v4, s14                        // s[sgprWorkGroup0] = s56 / s14
v_add_u32 v2, v2, 1                                // s[sgprWorkGroup0] = s56 / s14
s_mov_b64 exec, -1                                 // Reset exec
v_mul_lo_u32 v3, v2, s14                           // s[sgprWorkGroup0] = s56 / s14
v_sub_u32 v4, s56, v3                              // s[sgprWorkGroup0] = s56 / s14
v_readfirstlane_b32 s[sgprWorkGroup0], v2          // quotient
v_readfirstlane_b32 s[sgprWorkGroup1], v4          // remainder
s_mul_i32 s[sgprWorkGroup1], s[sgprWorkGroup0], s14 // quotient * non-magic divisor
s_sub_u32 s[sgprWorkGroup1], s56, s[sgprWorkGroup1] // WorkGroup1=remainder
s_mul_i32 s13, s13, s12                            // blockId * WGM
s_add_u32 s[sgprWorkGroup1], s[sgprWorkGroup1], s13 // wg1 += blockId * WGM
label_WGM:

/******************************************/
/* End setupNewTile                       */
/******************************************/
/* Compute shared offsets used by m0 in DTL loads */
v_lshrrev_b32 v1, 0x6, v[vgprSerial]               // Wave Id
s_mov_b32 s56, 16                                  // A: row offset
v_mov_b32 v4, 0                                    // A: one wave per partition
v_mov_b32 v5, v1                                   // A: partition = waveId
v_lshlrev_b32 v4, 0x3, v4                          // A: local row offset
v_mul_lo_u32 v5, s56, v5                           // A: wave row offset
v_add_u32 v2, v4, v5                               // A: row offset
s_mov_b32 s56, 32                                  // B: row offset
v_mov_b32 v4, 0                                    // B: one wave per partition
v_mov_b32 v5, v1                                   // B: partition = waveId
v_lshlrev_b32 v4, 0x3, v4                          // B: local row offset
v_mul_lo_u32 v5, s56, v5                           // B: wave row offset
v_add_u32 v3, v4, v5                               // B: row offset
v_lshlrev_b32 v2, 0x7, v2                          // Apply wave-specific offset for A
v_lshlrev_b32 v3, 0x7, v3                          // Apply wave-specific offset for B
s_nop 0                                            // Wait for VGPR to be ready
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrA], v2 // Store base LDS offset, will be modified
v_readfirstlane_b32 s[sgprLocalWriteBaseAddrB], v3 // Store base LDS offset, will be modified
s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 0x2000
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
s_mul_hi_u32 s91, s[sgprWorkGroup0], 16            // WorkGroup[01] * roundup(MT/1)
s_mul_i32 s90, s[sgprWorkGroup0], 16               // WorkGroup[01] * roundup(MT/1)
s_sub_u32 s88, s[sgprSizeI], s90                   // numToEnd = size - WG*MT
s_min_u32 s88, s88, 16                             // min (numBlkToEnd, roundup(MT/1))
s_sub_u32 s88, s88, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s89, s88, s[sgprStrideA0I]            // numLine * stride
s_mul_i32 s88, s88, s[sgprStrideA0I]               // numLine * stride
s_add_u32 s88, s88, 512                            // + DepthU (one K step)
s_lshl_b32 s[sgprSrdA+2], s88, 0                   // buffer_load limit for A (tile-boundary, avoids 32-bit overflow) (multiple bpe)
s_mul_hi_u32 s91, s90, s[sgprStrideA0I]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s90, s90, s[sgprStrideA0I]               // tlu=0, scaled tile-offset by stride
s_mul_i32 s88, s[sgprStreamKLocalStart], 512       // StreamK tile start offset
s_mul_hi_u32 s89, s88, constStrideAL               // StreamK tile start offset
s_mul_i32 s88, s88, constStrideAL                  // StreamK tile start offset
s_add_u32 s90, s90, s88                            // accum GsuOffset term to tilestart
s_addc_u32 s91, s91, s89                           // accum GsuOffset term to tilestart
s_and_b32 s56, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s56, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadA
s_mul_i32 s88, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadA_End
s_add_u32 s88, s88, s[sgprAddressA+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s89, s[sgprAddressA+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdA:sgprSrdA+1], s[88:89], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[88:89], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xe4 // Load batchOffsetA from kernel args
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
s_mul_hi_u32 s91, s[sgprWorkGroup0], 16            // WorkGroup[01] * MT
s_mul_i32 s90, s[sgprWorkGroup0], 16               // WorkGroup[01] * MT
s_lshr_b32 s90, s90, 5                             // floor(WG*MT / 32) -> swizzle-group units
s_add_u32 s88, s[sgprSizeI], 31                    // size + 32 - 1
s_lshr_b32 s88, s88, 5                             // roundup(size/32)
s_sub_u32 s88, s88, s90                            // numBlkToEnd = roundUp(size/32) - tileStart_blk
s_min_u32 s88, s88, 1                              // min (numBlkToEnd, roundup(MT/32))
s_sub_u32 s88, s88, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s89, s88, s[sgprStrideMXSA0I]         // numLine * stride
s_mul_i32 s88, s88, s[sgprStrideMXSA0I]            // numLine * stride
s_add_u32 s[sgprSrdMXSA+2], s88, 512               // buffer_load limit for MXSA
s_mul_hi_u32 s91, s90, s[sgprStrideMXSA0I]         // tlu=0, scaled tile-offset by stride
s_mul_i32 s90, s90, s[sgprStrideMXSA0I]            // tlu=0, scaled tile-offset by stride
s_and_b32 s[sgprScaleStartParityMXSA], s[sgprWorkGroup0], 1 // MXSA: workgroup starts in the 2nd half of a swizzle group? (LR parity)
s_mul_i32 s88, s[sgprStreamKLocalStart], 512       // StreamK tile start offset
s_mul_hi_u32 s89, s88, 1                           // StreamK tile start offset
s_mul_i32 s88, s88, 1                              // StreamK tile start offset
s_add_u32 s90, s90, s88                            // accum GsuOffset term to tilestart
s_addc_u32 s91, s91, s89                           // accum GsuOffset term to tilestart
s_and_b32 s56, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s56, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadMXSA
s_mul_i32 s88, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadMXSA_End
s_add_u32 s88, s88, s[sgprAddressMXSA+0]           // Offsetting to the location [Lower half of address]
s_addc_u32 s89, s[sgprAddressMXSA+1], 0            // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdMXSA:sgprSrdMXSA+1], s[88:89], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[88:89], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xec // Load batchOffsetMXSA from kernel args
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
s_mul_hi_u32 s91, s[sgprWorkGroup1], 32            // WorkGroup[01] * roundup(MT/1)
s_mul_i32 s90, s[sgprWorkGroup1], 32               // WorkGroup[01] * roundup(MT/1)
s_sub_u32 s88, s[sgprSizeJ], s90                   // numToEnd = size - WG*MT
s_min_u32 s88, s88, 32                             // min (numBlkToEnd, roundup(MT/1))
s_sub_u32 s88, s88, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s89, s88, s[sgprStrideB1J]            // numLine * stride
s_mul_i32 s88, s88, s[sgprStrideB1J]               // numLine * stride
s_add_u32 s88, s88, 512                            // + DepthU (one K step)
s_lshl_b32 s[sgprSrdB+2], s88, 0                   // buffer_load limit for B (tile-boundary, avoids 32-bit overflow) (multiple bpe)
s_mul_hi_u32 s91, s90, s[sgprStrideB1J]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s90, s90, s[sgprStrideB1J]               // tlu=0, scaled tile-offset by stride
s_mul_i32 s88, s[sgprStreamKLocalStart], 512       // StreamK tile start offset
s_mul_hi_u32 s89, s88, constStrideBL               // StreamK tile start offset
s_mul_i32 s88, s88, constStrideBL                  // StreamK tile start offset
s_add_u32 s90, s90, s88                            // accum GsuOffset term to tilestart
s_addc_u32 s91, s91, s89                           // accum GsuOffset term to tilestart
s_and_b32 s56, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s56, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadB
s_mul_i32 s88, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadB_End
s_add_u32 s88, s88, s[sgprAddressB+0]              // Offsetting to the location [Lower half of address]
s_addc_u32 s89, s[sgprAddressB+1], 0               // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdB:sgprSrdB+1], s[88:89], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[88:89], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xec // Load batchOffsetB from kernel args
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
s_mul_hi_u32 s91, s[sgprWorkGroup1], 1             // WorkGroup[01] * roundup(MT/32)
s_mul_i32 s90, s[sgprWorkGroup1], 1                // WorkGroup[01] * roundup(MT/32)
s_add_u32 s88, s[sgprSizeJ], 31                    // size + 32 - 1
s_lshr_b32 s88, s88, 5                             // roundup(size/32)
s_sub_u32 s88, s88, s90                            // numBlkToEnd = roundUp(size/32) - tileStart_blk
s_min_u32 s88, s88, 1                              // min (numBlkToEnd, roundup(MT/32))
s_sub_u32 s88, s88, 1                              // numLine = min - 1 (0-based index)
s_mul_hi_u32 s89, s88, s[sgprStrideMXSB1J]         // numLine * stride
s_mul_i32 s88, s88, s[sgprStrideMXSB1J]            // numLine * stride
s_add_u32 s[sgprSrdMXSB+2], s88, 512               // buffer_load limit for MXSB
s_mul_hi_u32 s91, s90, s[sgprStrideMXSB1J]         // tlu=0, scaled tile-offset by stride
s_mul_i32 s90, s90, s[sgprStrideMXSB1J]            // tlu=0, scaled tile-offset by stride
s_mul_i32 s88, s[sgprStreamKLocalStart], 512       // StreamK tile start offset
s_mul_hi_u32 s89, s88, 1                           // StreamK tile start offset
s_mul_i32 s88, s88, 1                              // StreamK tile start offset
s_add_u32 s90, s90, s88                            // accum GsuOffset term to tilestart
s_addc_u32 s91, s91, s89                           // accum GsuOffset term to tilestart
s_and_b32 s56, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s56, 3                                // ArgType == 3 for General Batched GEMM
s_cbranch_scc0 label_StridedBatchedGemmLoadMXSB
s_mul_i32 s88, 8, s[sgprWorkGroup2]                // Compute Offset into Pointer Array
s_cmp_eq_u32 s[sgprSizesSum], 0x0                  // Don't dereference Pointer array if SizesSum == 0
s_cbranch_scc1 label_StridedBatchedGemmLoadMXSB_End
s_add_u32 s88, s88, s[sgprAddressMXSB+0]           // Offsetting to the location [Lower half of address]
s_addc_u32 s89, s[sgprAddressMXSB+1], 0            // Offsetting to the location [Higher half of address]
s_load_dwordx2 s[sgprSrdMXSB:sgprSrdMXSB+1], s[88:89], 0 // Load the Matrix Address in the Pointer Array
s_waitcnt lgkmcnt(0)                               // Wait for pointer-array SRD load before reusing base SGPR
s_load_dwordx2 s[88:89], s[sgprKernArgAddress:sgprKernArgAddress+1], 0xec // Load batchOffsetMXSB from kernel args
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
/* TileInfo(tc=A, geometry=ABTilePair, mmaTileShape=[16, 128], localMMATileGrid=[1, 4], localSubtileGrid=[1, 4]) */
/* TileInfo(tc=B, geometry=ABTilePair, mmaTileShape=[16, 128], localMMATileGrid=[2, 4], localSubtileGrid=[2, 4]) */
/* TileInfo(tc=MXSA, geometry=MXScaleTilePair, mmaTileShape=[16, 4], localMMATileGrid=[1, 4], localSubtileGrid=[1, 1]) */
/* TileInfo(tc=MXSB, geometry=MXScaleTilePair, mmaTileShape=[16, 4], localMMATileGrid=[2, 4], localSubtileGrid=[1, 1]) */
/* TileInfo(tc=D, geometry=CDTile_1x1, mmaTileShape=[16, 16], localMMATileGrid=[1, 2], localSubtileGrid=[1.0, 2.0]) */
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
// Allocating v[18] for MXSB LR
// Allocating v[19] for MXSB LR Swap
/* GR Offset Calculation for Subtile Based Tiling */
v_lshrrev_b32 v25, 0x6, v[vgprSerial]              // Wave Id
v_and_b32 v26, v[vgprSerial], 63
v_and_b32 v20, v[vgprSerial], 7                    // get col_id in wave for 16B load
v_lshrrev_b32 v22, 0x3, v26                        // row id within wave
/* Swizzling */
v_lshrrev_b32 v27, 0x3, v26                        // row id within wave
v_lshrrev_b32 v27, 0x1, v27                        // lds row id
v_and_b32 v28, v27, 0x1                            // swap_bit = ldsRowId & 1
v_lshlrev_b32 v28, 0x2, v28                        // swap_bit * 4
v_xor_b32 v20, v20, v28                            // FP8 step1: block-swap colIdA
v_mov_b32 v21, v20                                 // colIdB = colIdA
v_and_b32 v28, v25, 0x1                            // wave_half = waveId & 1
v_lshlrev_b32 v28, 0x1, v28                        // rotation = wave_half * 2
s_mov_b32 s57, 16                                  // A: row offset
v_mov_b32 v27, 0                                   // A: one wave per partition
v_mov_b32 v28, v25                                 // A: partition = waveId
v_lshlrev_b32 v27, 0x3, v27                        // A: local row offset
v_mul_lo_u32 v28, s57, v28                         // A: wave row offset
v_add_u32 v23, v27, v28                            // A: row offset
s_mov_b32 s57, 32                                  // B: row offset
v_mov_b32 v27, 0                                   // B: one wave per partition
v_mov_b32 v28, v25                                 // B: partition = waveId
v_lshlrev_b32 v27, 0x3, v27                        // B: local row offset
v_mul_lo_u32 v28, s57, v28                         // B: wave row offset
v_add_u32 v24, v27, v28                            // B: row offset
v_add_u32 v23, v22, v23                            // A: row offset
v_lshlrev_b32 v28, 0x4, v20                        // scale col_id by load_width
v_mul_lo_u32 v27, s[sgprStrideA0I], v23            // A: rowId * stride
v_lshlrev_b32 v27, 0x3, v27                        // A: rowId*stride*bpe
v_lshrrev_b32 v27, 0x3, v27                        // to bytes
v_add_u32 v1, v28, v27                             // A: GR row_offset
v_add_u32 v23, 8, v23                              // A: advance row for GR offset 1
v_and_b32 v28, v20, 0x4                            // A: block_bit = colId & 4
v_and_b32 v27, v20, 0x3                            // A: K_group = colId & 3
v_add_u32 v27, v27, 0x2                            // A: K_group + 2
v_and_b32 v27, v27, 0x3                            // A: (K_group+2) % 4
v_add_u32 v27, v27, v28                            // A: K_group_rot + block_bit
v_lshlrev_b32 v29, 0x4, v27                        // scale col_id by load_width
v_mul_lo_u32 v28, s[sgprStrideA0I], v23            // A: rowId * stride
v_lshlrev_b32 v28, 0x3, v28                        // A: rowId*stride*bpe
v_lshrrev_b32 v28, 0x3, v28                        // to bytes
v_add_u32 v2, v29, v28                             // A: GR row_offset
v_add_u32 v24, v22, v24                            // B: row offset
v_lshlrev_b32 v28, 0x4, v21                        // scale col_id by load_width
v_mul_lo_u32 v27, s[sgprStrideB1J], v24            // B: rowId * stride
v_lshlrev_b32 v27, 0x3, v27                        // B: rowId*stride*bpe
v_lshrrev_b32 v27, 0x3, v27                        // to bytes
v_add_u32 v7, v28, v27                             // B: GR row_offset
v_add_u32 v24, 8, v24                              // B: advance row for GR offset 1
v_and_b32 v28, v21, 0x4                            // B: block_bit = colId & 4
v_and_b32 v27, v21, 0x3                            // B: K_group = colId & 3
v_add_u32 v27, v27, 0x2                            // B: K_group + 2
v_and_b32 v27, v27, 0x3                            // B: (K_group+2) % 4
v_add_u32 v27, v27, v28                            // B: K_group_rot + block_bit
v_lshlrev_b32 v29, 0x4, v27                        // scale col_id by load_width
v_mul_lo_u32 v28, s[sgprStrideB1J], v24            // B: rowId * stride
v_lshlrev_b32 v28, 0x3, v28                        // B: rowId*stride*bpe
v_lshrrev_b32 v28, 0x3, v28                        // to bytes
v_add_u32 v8, v29, v28                             // B: GR row_offset
s_mul_i32 s56, 0x10, s[sgprStrideB1J]              // B: 16 rows offset, stride 16, 1
/* LR Offset Calculation for Subtile Based Tiling */
v_and_b32 v20, v[vgprSerial], 15                   // lane16 = laneId % 16
v_and_b32 v21, v[vgprSerial], 63                   // laneId
v_lshrrev_b32 v21, 0x4, v21                        // lane16Group = laneId // 16
v_lshrrev_b32 v22, 0x3, v20                        // lane16 >> 3 (1 if M-row >= 8)
v_lshlrev_b32 v22, 0x1, v22                        // rotation = 2 * (lane16 >> 3)
v_add_u32 v24, v21, v22                            // lane16Group + rotation
v_and_b32 v24, v24, 0x3                            // finalColId = (lane16Group + rotation) % 4
v_lshrrev_b32 v22, 0x1, v20                        // lane16 >> 1
v_and_b32 v22, v22, 0x1                            // swap_bit
v_lshlrev_b32 v22, 0x2, v22                        // swap_val = swap_bit * 4
v_add_u32 v24, v24, v22                            // colOffset_0 = finalColId + swap_val
v_xor_b32 v25, v24, 0x4                            // colOffset_1 = colOffset_0 ^ 4
v_lshlrev_b32 v23, 0x7, v20                        // rowOffset = lane16 * 128
v_lshlrev_b32 v3, 0x4, v24                         // A: col0 * 16
v_add_u32 v3, v3, v23                              // A: offset[0]
v_lshlrev_b32 v5, 0x4, v25                         // A: col1 * 16
v_add_u32 v5, v5, v23                              // A: offset[1]
v_lshlrev_b32 v9, 0x4, v24                         // B: col0 * 16
v_add_u32 v9, v9, v23                              // B: offset[0]
v_lshlrev_b32 v11, 0x4, v25                        // B: col1 * 16
v_add_u32 v11, v11, v23                            // B: offset[1]
v_lshrrev_b32 v20, 0x6, v[vgprSerial]              // waveId
s_mov_b32 s57, 0x800                               // A: interleave stride
v_mul_lo_u32 v20, s57, v20
v_add_u32 v3, v3, v20                              // A: wave partition LR offset
v_add_u32 v5, v5, v20                              // A: wave partition LR offset
v_lshrrev_b32 v20, 0x6, v[vgprSerial]              // waveId
s_mov_b32 s57, 0x1000                              // B: interleave stride
v_mul_lo_u32 v20, s57, v20
v_add_u32 v9, v9, v20                              // B: wave partition LR offset
v_add_u32 v11, v11, v20                            // B: wave partition LR offset
s_mov_b32 s57, 8192                                // ldsStartOffsetB
v_add_u32 v9, s57, v9                              // B matrix offset in LDS
v_add_u32 v11, s57, v11                            // B matrix offset in LDS
s_mov_b32 s57, 26624                               // Store Total Lds Size for one buffer
v_add_u32 v4, v3, s57
v_xor_b32 v4, v3, v4
v_add_u32 v6, v5, s57
v_xor_b32 v6, v5, v6
v_add_u32 v10, v9, s57
v_xor_b32 v10, v9, v10
v_add_u32 v12, v11, s57
v_xor_b32 v12, v11, v12
// Computing GR Offset for MXSA
v_lshrrev_b32 v20, 0x5, v[vgprSerial]              // MXSA: groupId = serial / 32, threadId = serial % 32
v_and_b32 v13, 0x1f, v[vgprSerial]                 // MXSA: groupId = serial / 32, threadId = serial % 32
s_lshl_b32 s57, s[sgprScaleGroupSpanMXSA], 0       // *= bpe (1)
v_mul_lo_u32 v20, s57, v20                         // Apply scaleMXSA stride to each group
v_lshlrev_b32 v13, 0x4, v13                        // Scale by load width for each thread in group
v_add_u32 v13, v13, v20                            // Final offset calc
// Computing GR Offset for MXSB
v_lshrrev_b32 v20, 0x5, v[vgprSerial]              // MXSB: groupId = serial / 32, threadId = serial % 32
v_and_b32 v17, 0x1f, v[vgprSerial]                 // MXSB: groupId = serial / 32, threadId = serial % 32
s_lshl_b32 s57, s[sgprScaleGroupSpanMXSB], 0       // *= bpe (1)
v_mul_lo_u32 v20, s57, v20                         // Apply scaleMXSB stride to each group
v_lshlrev_b32 v17, 0x4, v17                        // Scale by load width for each thread in group
v_add_u32 v17, v17, v20                            // Final offset calc
/* LR Offset Calculation for Scale Tensors */
v_lshrrev_b32 v20, 0x6, v[vgprSerial]              // scale: waveId
v_and_b32 v21, 0, v20                              // scaleMXSA: waveId % 2
s_mov_b32 s57, 512                                 // scaleMXSA: scale region
v_mul_lo_u32 v15, s57, v21                         // scaleMXSA: partition offset
v_lshrrev_b32 v21, 0, v20                          // scaleMXSB: waveId / numWavesM
s_mov_b32 s57, 512                                 // scaleMXSB: scale region
v_mul_lo_u32 v18, s57, v21                         // scaleMXSB: partition offset
v_and_b32 v20, v[vgprSerial], 63                   // scale: laneId
v_lshlrev_b32 v20, 0x2, v20                        // scale: laneId * 4
v_add_u32 v15, v20, v15                            // scaleA: lrOffset = laneId * 4
v_add_u32 v18, v20, v18                            // scaleB: lrOffset = laneId * 4
s_mov_b32 s57, 0x6000                              // scale: LDS offset for A scale
v_add_u32 v15, v15, s57                            // scaleA: +=LDS offset
s_mov_b32 s57, 0x6400                              // scale: LDS offset for B scale
v_add_u32 v18, v18, s57                            // scaleB: +=LDS offset
s_mov_b32 s57, 26624                               // scale: total LDS size for swap
v_add_u32 v19, v18, s57                            // scaleMXSB: LR swap
v_xor_b32 v19, v18, v19                            // scaleMXSB: LR swap
v_mov_b32 v14, s[sgprScaleStartParityMXSA]         // scaleMXSA: p (workgroup starts mid-group)
v_mov_b32 v16, 0x3010301                           // scaleMXSA: selector delta for a start mid-group
v_mul_lo_u32 v14, v16, v14                         // scaleMXSA: p * delta
v_mov_b32 v16, 0x3020100                           // scaleMXSA: identity byte selector
v_add_u32 v14, v14, v16                            // scaleMXSA: v_perm selector
v_mov_b32 v16, 0x6800                              // scaleMXSA: total LDS size for swap
v_add_u32 v16, v15, v16                            // scaleMXSA: LR swap
v_xor_b32 v16, v15, v16                            // scaleMXSA: LR swap
s_sub_u32 s[sgprLoopCounterL], s[sgprStreamKLocalEnd], s[sgprStreamKLocalStart] // StreamK loop counter = localEnd - localStart
v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0                // s[Alpha] == 0.0f ?
s_cbranch_vccz label_SKAlphaCheck_1                // branch if s[Alpha] != 0
s_mov_b32 s[sgprLoopCounterL], 0                   // Skip iterations
label_SKAlphaCheck_1:
s_and_b32 s89, 511, s[sgprSizesSum+0]              // s89 = s[sgprSizesSum+0] % 512
s_cmp_eq_u32 s89, 0                                // numIterL == 0
s_cselect_b32 s88, 0, 1                            // check if size uses tail loop
s_cmp_eq_u32 s[sgprStreamKLocalEnd], s[sgprItersPerTile] // Check if WG processes final iteration of tile
s_cselect_b32 s88, s88, 0                          // this WG runs tail loop
s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], s88 // Adjust loop counter for tail loop
s_max_i32 s[sgprLoopCounterL], s[sgprLoopCounterL], 0 // Avoid setting negative value to loopCounter
s_mov_b32 s[sgprOrigLoopCounter], s[sgprLoopCounterL] // copy loop counter
// Agprs used for D mma tile 0: [0, 1, 2, 3]
// Agprs used for D mma tile 1: [4, 5, 6, 7]
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // K < DepthU? skip prefetch GR to initC
s_cbranch_scc1 label_SkipPreloopGR                 // K < DepthU: skip prefetch GR, still run initC
/* PRELOOP start */
/* partition=0 subIterK=0 */
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1920
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2944
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3840
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4864
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5760
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6784
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3968
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4992
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7936
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8960
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11904
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12928
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3072
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6016
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7040
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:128 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 9984
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:256 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11008
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:256 lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 13952
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:384 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14976
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:384 lds // grBaseId = 14, i= 1
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
buffer_load_dwordx4 v17, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 s[sgprSrdA], s[sgprSrdA], 512            // A: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
/* Emit code to swap A GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 512            // B: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Scale SRD update: MXSA += 512 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 512      // MXSA: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale SRD update: MXSB += 512 */
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 512      // MXSB: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
/* Emit code to swap MXSB GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
label_SkipPreloopGR:
/* Init D vgprTiles to zero */
v_accvgpr_write acc0, 0                            // initD zero-src v0
v_accvgpr_write acc1, 0                            // initD zero-src v1
v_accvgpr_write acc2, 0                            // initD zero-src v2
v_accvgpr_write acc3, 0                            // initD zero-src v3
v_accvgpr_write acc4, 0                            // initD zero-src v4
v_accvgpr_write acc5, 0                            // initD zero-src v5
v_accvgpr_write acc6, 0                            // initD zero-src v6
v_accvgpr_write acc7, 0                            // initD zero-src v7
v_accvgpr_write acc0, 0                            // initD
v_accvgpr_write acc1, 0                            // initD
v_accvgpr_write acc2, 0                            // initD
v_accvgpr_write acc3, 0                            // initD
v_accvgpr_write acc4, 0                            // initD
v_accvgpr_write acc5, 0                            // initD
v_accvgpr_write acc6, 0                            // initD
v_accvgpr_write acc7, 0                            // initD
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // K < DepthU? initC done, run tail only
s_cbranch_scc1 label_SkipToEnd                     // K < DepthU: jump to tail loop
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[20:23], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[44:47], v9 offset:2048              // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v11 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b32 v68, v15 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v70, v18 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
s_cmp_le_u32 s[sgprLoopCounterL], 1                // LoopCounter LE 1?
s_cbranch_scc1 label_SkipToNLL                     // skip to NLL
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3072
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:0 lds // grBaseId = 2, i= 1
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
buffer_load_dwordx4 v17, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1920
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2944
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3968
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4992
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6016
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7040
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:128 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3840
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4864
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7936
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8960
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 9984
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:256 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11008
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:256 lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5760
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6784
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11904
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12928
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 13952
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:384 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14976
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:384 lds // grBaseId = 14, i= 1
s_cmp_le_u32 s[sgprLoopCounterL], 2                // LoopCounter LE 2?
s_cbranch_scc1 label_SkipToNGLL                    // skip to NGLL
/* PRELOOP end */
/* MAINLOOP */
.align 16
label_LoopBeginL:
/* MAINLOOP_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_perm_b32 v68, v68, v68, v14                      // scaleMXSA[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[36:43], acc[0:3], v68, v70 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(38)                                // Wait GR (per-subIterK): A=6 B=12 SA=1 SB=1
s_barrier                                          // Barrier
ds_read_b128 v[28:31], v3 offset:2048              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:2048              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v9 offset:4096              // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v11 offset:4096             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v9 offset:6144              // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v11 offset:6144             // SubtileB[1, 1] subIterK=0 read=1
ds_read_b32 v69, v15 offset:256                    // scaleMXSA[group0,K=2]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
s_add_u32 s[sgprSrdA], s[sgprSrdA], 512            // A: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
/* Emit code to swap A GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 s[sgprSrdB], s[sgprSrdB], 512            // B: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3072
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:0 lds // grBaseId = 2, i= 1
/* Scale SRD update: MXSA += 512 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 512      // MXSA: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[20:27], v[44:51], acc[4:7], v68, v70 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[52:59], acc[0:3], v68, v70 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(39)                                // Wait GR (per-subIterK): A=6 B=12 SA=2 SB=1
s_barrier                                          // Barrier
ds_read_b128 v[20:23], v3 offset:4096              // SubtileA[0, 2] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:4096              // SubtileA[0, 2] subIterK=0 read=1
ds_read_b128 v[36:39], v9 offset:8192              // SubtileB[0, 2] subIterK=0 read=0
ds_read_b128 v[40:43], v11 offset:8192             // SubtileB[0, 2] subIterK=0 read=1
ds_read_b128 v[44:47], v9 offset:10240             // SubtileB[1, 2] subIterK=0 read=0
ds_read_b128 v[48:51], v11 offset:10240            // SubtileB[1, 2] subIterK=0 read=1
ds_read_b32 v71, v18 offset:256                    // scaleMXSB[group0,K=2]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
/* Scale SRD update: MXSB += 512 */
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 512      // MXSB: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
/* Emit code to swap MXSB GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
buffer_load_dwordx4 v17, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1920
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2944
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3968
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4992
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[60:67], acc[4:7], v68, v70 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
/* partition=0 subIterK=2 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_perm_b32 v69, v69, v69, v14                      // scaleMXSA[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[36:43], acc[0:3], v69, v71 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=2] * B[0,K=2]
s_waitcnt vmcnt(38)                                // Wait GR (per-subIterK): A=6 B=11 SA=2 SB=2
s_barrier                                          // Barrier
ds_read_b128 v[28:31], v3 offset:6144              // SubtileA[0, 3] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:6144              // SubtileA[0, 3] subIterK=0 read=1
ds_read_b128 v[52:55], v9 offset:12288             // SubtileB[0, 3] subIterK=0 read=0
ds_read_b128 v[56:59], v11 offset:12288            // SubtileB[0, 3] subIterK=0 read=1
ds_read_b128 v[60:63], v9 offset:14336             // SubtileB[1, 3] subIterK=0 read=0
ds_read_b128 v[64:67], v11 offset:14336            // SubtileB[1, 3] subIterK=0 read=1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6016
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7040
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:128 lds // grBaseId = 6, i= 1
s_barrier                                          // Barrier
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3840
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4864
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7936
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8960
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 9984
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:256 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11008
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:256 lds // grBaseId = 10, i= 1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[20:27], v[44:51], acc[4:7], v69, v71 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=2] * B[1,K=2]
/* partition=0 subIterK=3 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[52:59], acc[0:3], v69, v71 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=3] * B[0,K=3]
s_waitcnt vmcnt(38)                                // Wait GR (per-subIterK): A=6 B=12 SA=1 SB=1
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
v_xor_b32 v18, v18, v19
ds_read_b128 v[20:23], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[44:47], v9 offset:2048              // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v11 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b32 v68, v15 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v70, v18 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
s_barrier                                          // Barrier
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5760
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6784
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11904
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12928
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 13952
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:384 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14976
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:384 lds // grBaseId = 14, i= 1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[60:67], acc[4:7], v69, v71 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=3] * B[1,K=3]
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
v_perm_b32 v68, v68, v68, v14                      // scaleMXSA[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[36:43], acc[0:3], v68, v70 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[28:31], v3 offset:2048              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:2048              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v9 offset:4096              // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v11 offset:4096             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v9 offset:6144              // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v11 offset:6144             // SubtileB[1, 1] subIterK=0 read=1
ds_read_b32 v69, v15 offset:256                    // scaleMXSA[group0,K=2]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
s_add_u32 s[sgprSrdA], s[sgprSrdA], 512            // A: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdA+1], s[sgprSrdA+1], 0         // A: carry
/* Emit code to swap A GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrA], s[sgprLocalWriteBaseAddrA], s[sgprSwapA]
s_add_u32 s[sgprSrdB], s[sgprSrdB], 512            // B: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdB+1], s[sgprSrdB+1], 0         // B: carry
/* Emit code to swap B GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], s[sgprSwapB]
/* Scale SRD update: MXSA += 512 */
s_add_u32 s[sgprSrdMXSA], s[sgprSrdMXSA], 512      // MXSA: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdMXSA+1], s[sgprSrdMXSA+1], 0   // MXSA: carry
/* Emit code to swap MXSA GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], s[sgprSwapMXSA]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[20:27], v[44:51], acc[4:7], v68, v70 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[52:59], acc[0:3], v68, v70 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[20:23], v3 offset:4096              // SubtileA[0, 2] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:4096              // SubtileA[0, 2] subIterK=0 read=1
ds_read_b128 v[36:39], v9 offset:8192              // SubtileB[0, 2] subIterK=0 read=0
ds_read_b128 v[40:43], v11 offset:8192             // SubtileB[0, 2] subIterK=0 read=1
ds_read_b128 v[44:47], v9 offset:10240             // SubtileB[1, 2] subIterK=0 read=0
ds_read_b128 v[48:51], v11 offset:10240            // SubtileB[1, 2] subIterK=0 read=1
ds_read_b32 v71, v18 offset:256                    // scaleMXSB[group0,K=2]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
/* Scale SRD update: MXSB += 512 */
s_add_u32 s[sgprSrdMXSB], s[sgprSrdMXSB], 512      // MXSB: advance SRD by 512 bytes
s_addc_u32 s[sgprSrdMXSB+1], s[sgprSrdMXSB+1], 0   // MXSB: carry
/* Emit code to swap MXSB GR m0 offsets */
s_xor_b32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSB], s[sgprSwapMXSB]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[60:67], acc[4:7], v68, v70 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
/* partition=0 subIterK=2 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_perm_b32 v69, v69, v69, v14                      // scaleMXSA[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[36:43], acc[0:3], v69, v71 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=2] * B[0,K=2]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[28:31], v3 offset:6144              // SubtileA[0, 3] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:6144              // SubtileA[0, 3] subIterK=0 read=1
ds_read_b128 v[52:55], v9 offset:12288             // SubtileB[0, 3] subIterK=0 read=0
ds_read_b128 v[56:59], v11 offset:12288            // SubtileB[0, 3] subIterK=0 read=1
ds_read_b128 v[60:63], v9 offset:14336             // SubtileB[1, 3] subIterK=0 read=0
ds_read_b128 v[64:67], v11 offset:14336            // SubtileB[1, 3] subIterK=0 read=1
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[20:27], v[44:51], acc[4:7], v69, v71 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=2] * B[1,K=2]
/* partition=0 subIterK=3 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[52:59], acc[0:3], v69, v71 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=3] * B[0,K=3]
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
v_xor_b32 v18, v18, v19
ds_read_b128 v[20:23], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[44:47], v9 offset:2048              // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[48:51], v11 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b32 v68, v15 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v70, v18 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[60:67], acc[4:7], v69, v71 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=3] * B[1,K=3]
/* NGLL_C0 end */
label_SkipToNLL:
/* NLL_C0 */
/* NLL_C0 start */
/* partition=0 subIterK=0 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_perm_b32 v68, v68, v68, v14                      // scaleMXSA[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[36:43], acc[0:3], v68, v70 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[28:31], v3 offset:2048              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:2048              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[52:55], v9 offset:4096              // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[56:59], v11 offset:4096             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[60:63], v9 offset:6144              // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[64:67], v11 offset:6144             // SubtileB[1, 1] subIterK=0 read=1
ds_read_b32 v69, v15 offset:256                    // scaleMXSA[group0,K=2]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[20:27], v[44:51], acc[4:7], v68, v70 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
/* partition=0 subIterK=1 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[52:59], acc[0:3], v68, v70 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[20:23], v3 offset:4096              // SubtileA[0, 2] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:4096              // SubtileA[0, 2] subIterK=0 read=1
ds_read_b128 v[36:39], v9 offset:8192              // SubtileB[0, 2] subIterK=0 read=0
ds_read_b128 v[40:43], v11 offset:8192             // SubtileB[0, 2] subIterK=0 read=1
ds_read_b128 v[44:47], v9 offset:10240             // SubtileB[1, 2] subIterK=0 read=0
ds_read_b128 v[48:51], v11 offset:10240            // SubtileB[1, 2] subIterK=0 read=1
ds_read_b32 v71, v18 offset:256                    // scaleMXSB[group0,K=2]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[60:67], acc[4:7], v68, v70 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
/* partition=0 subIterK=2 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_perm_b32 v69, v69, v69, v14                      // scaleMXSA[group0]: start-parity byte fix-up
s_nop 1                                            // scale fix-up -> MFMA: VALU write to MFMA read distance
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[36:43], acc[0:3], v69, v71 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=2] * B[0,K=2]
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
ds_read_b128 v[28:31], v3 offset:6144              // SubtileA[0, 3] subIterK=0 read=0
ds_read_b128 v[32:35], v5 offset:6144              // SubtileA[0, 3] subIterK=0 read=1
ds_read_b128 v[52:55], v9 offset:12288             // SubtileB[0, 3] subIterK=0 read=0
ds_read_b128 v[56:59], v11 offset:12288            // SubtileB[0, 3] subIterK=0 read=1
ds_read_b128 v[60:63], v9 offset:14336             // SubtileB[1, 3] subIterK=0 read=0
ds_read_b128 v[64:67], v11 offset:14336            // SubtileB[1, 3] subIterK=0 read=1
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[20:27], v[44:51], acc[4:7], v69, v71 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=2] * B[1,K=2]
/* partition=0 subIterK=3 */
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[28:35], v[52:59], acc[0:3], v69, v71 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=3] * B[0,K=3]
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
v_xor_b32 v18, v18, v19
s_barrier                                          // Barrier
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[28:35], v[60:67], acc[4:7], v69, v71 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=3] * B[1,K=3]
/* NLL_C0 end */
s_branch label_SkipToEnd                           // skip other exit paths
label_SkipToEnd:

// numIterL = LOCAL_SPLITU * min(sizeL % LOCAL_DEPTHU, DEPTHU / LOCAL_SPLITU)
s_and_b32 s[sgprLoopCounterL], 511, s[sgprSizesSum+0] // s[sgprLoopCounterL] = s[sgprSizesSum+0] % 512
s_cmp_lt_u32 s[sgprStreamKLocalEnd], s[sgprItersPerTile] // Check if WG processes final iteration of tile
s_cmov_b32 s[sgprLoopCounterL], 0                  // This WG not completing tile
s_cmp_eq_u32 s[sgprLoopCounterL], 0                // numIterL == 0
s_mov_b32 s[sgprOrigLoopCounter], 0                // repurpose to count each localRead increment
s_cbranch_scc1 label_SkipTailLoopL                 // skip to end of tail loop b/c numIter==0

/* Tighten Srd{A,B}+2 for tail loop: -= (DepthU - roundUp(K_rem,1)) * bpe (* K-row stride when TLU=1) */
s_sub_u32 s88, 512, s[sgprLoopCounterL]            // delta_K = DepthU - K_rem
s_lshl_b32 s89, s88, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdA+2], s[sgprSrdA+2], s89        // SrdA+2 -= delta_bytes (tail-loop tight)
s_lshl_b32 s89, s88, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdB+2], s[sgprSrdB+2], s89        // SrdB+2 -= delta_bytes (tail-loop tight)

/* Tighten Srd{MXSA,MXSB}+2 for tail loop: -= (DepthU - roundUp(K_rem,256)) * bpkE=1 (* K-row stride when TLU=1) */
s_add_u32 s88, s[sgprLoopCounterL], 255            // K_rem + (K_pad-1) for roundUp
s_and_b32 s88, s88, 0xffffff00                     // K_rem_aligned = roundUp(K_rem, 256)
s_sub_u32 s88, 512, s88                            // delta_K = DepthU - K_rem_aligned (>= 0)
s_lshl_b32 s89, s88, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], s89  // SrdMXSA+2 -= delta_bytes (tail-loop tight)
s_lshl_b32 s89, s88, 0                             // delta_bytes (multiple bpe)
s_sub_u32 s[sgprSrdMXSB+2], s[sgprSrdMXSB+2], s89  // SrdMXSB+2 -= delta_bytes (tail-loop tight)
/* TAILLOOP */
v_and_b32 v46, 63, v[vgprSerial]                   // tail_kReg = Serial & 63 (Serial % 64)
v_lshrrev_b32 v46, 4, v46                          // tail_kReg >>= 4 (tail_kReg / 16)
v_lshlrev_b32 v47, 5, v46                          // laneK_0 = tail_kReg << 5 (tail_kReg * 32)
v_sub_i32 v48, s[sgprLoopCounterL], v47            // diff = rem - laneK_0 (shared across all subIterK)
/* TAILLOOP start */
/* partition=0 subIterK=0 */
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 0
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1024
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 1920
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 2944
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:128 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 3840
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 4864
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:256 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 5760
buffer_load_dwordx4 v1, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrA], 6784
buffer_load_dwordx4 v2, s[sgprSrdA:sgprSrdA+3], 0 offen offset:384 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 0
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 1024
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:0 lds // grBaseId = 0, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3968
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 4992
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:128 lds // grBaseId = 4, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7936
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 8, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 8960
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:256 lds // grBaseId = 8, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11904
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 12, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 12928
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], 0 offen offset:384 lds // grBaseId = 12, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 2048
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:0 lds // grBaseId = 2, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 3072
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:0 lds // grBaseId = 2, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 6016
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:128 lds // grBaseId = 6, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 7040
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:128 lds // grBaseId = 6, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 9984
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:256 lds // grBaseId = 10, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 11008
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:256 lds // grBaseId = 10, i= 1
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 13952
buffer_load_dwordx4 v7, s[sgprSrdB:sgprSrdB+3], s56 offen offset:384 lds // grBaseId = 14, i= 0
s_add_u32 m0, s[sgprLocalWriteBaseAddrB], 14976
buffer_load_dwordx4 v8, s[sgprSrdB:sgprSrdB+3], s56 offen offset:384 lds // grBaseId = 14, i= 1
/* Scale GR: MXSA (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSA]        // scaleMXSA: M0 = scaleLdsBase
buffer_load_dwordx4 v13, s[sgprSrdMXSA:sgprSrdMXSA+3], 0 offen offset:0 lds // scaleMXSA: DTL b128 load
/* Scale GR: MXSB (DTL: BufferLoadB128 -> LDS) */
s_mov_b32 m0, s[sgprLocalWriteBaseAddrMXSB]        // scaleMXSB: M0 = scaleLdsBase
buffer_load_dwordx4 v17, s[sgprSrdMXSB:sgprSrdMXSB+3], 0 offen offset:0 lds // scaleMXSB: DTL b128 load
s_waitcnt vmcnt(0)                                 // Wait GR (per-subIterK): A=0 B=0 SA=0 SB=0
s_barrier                                          // Barrier
/* partition=0 subIterK=1 */
ds_read_b128 v[20:23], v3 offset:0                 // SubtileA[0, 0] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:0                 // SubtileA[0, 0] subIterK=0 read=1
ds_read_b128 v[28:31], v9 offset:0                 // SubtileB[0, 0] subIterK=0 read=0
ds_read_b128 v[32:35], v11 offset:0                // SubtileB[0, 0] subIterK=0 read=1
ds_read_b128 v[36:39], v9 offset:2048              // SubtileB[1, 0] subIterK=0 read=0
ds_read_b128 v[40:43], v11 offset:2048             // SubtileB[1, 0] subIterK=0 read=1
ds_read_b32 v44, v15 offset:0                      // scaleMXSA[group0,K=0]: load 4B from LDS
ds_read_b32 v45, v18 offset:0                      // scaleMXSB[group0,K=0]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_perm_b32 v44, v44, v44, v14                      // scaleMXSA[group0]: start-parity byte fix-up
v_cmp_lt_i32 s[58:59], v48, 1                      // mask: diff < 1 (laneK_0 >= rem)
v_cndmask_b32 v46, -1, 0, s[58:59]                 // mask = (diff < 1) ? 0 : -1
v_and_b32 v44, v44, v46                            // mask scale vgpr (reuse A/B mask, subIterK=0)
v_and_b32 v45, v45, v46                            // mask scale vgpr (reuse A/B mask, subIterK=0)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[28:35], acc[0:3], v44, v45 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=0] * B[0,K=0]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[20:27], v[36:43], acc[4:7], v44, v45 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=0] * B[1,K=0]
s_mov_b32 s57, 0x80                                // stage literal 128 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s57              // LoopCounter LE 128?
s_cbranch_scc1 label_SkipTailLoopL                 // early-exit tail after subIterK=0 (no valid K left)
/* partition=0 subIterK=2 */
ds_read_b128 v[20:23], v3 offset:2048              // SubtileA[0, 1] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:2048              // SubtileA[0, 1] subIterK=0 read=1
ds_read_b128 v[28:31], v9 offset:4096              // SubtileB[0, 1] subIterK=0 read=0
ds_read_b128 v[32:35], v11 offset:4096             // SubtileB[0, 1] subIterK=0 read=1
ds_read_b128 v[36:39], v9 offset:6144              // SubtileB[1, 1] subIterK=0 read=0
ds_read_b128 v[40:43], v11 offset:6144             // SubtileB[1, 1] subIterK=0 read=1
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_mov_b32 s57, 0x81                                // stage literal 129 (non-inline)
v_cmp_lt_i32 s[58:59], v48, s57                    // mask: diff < 129 (laneK_1 >= rem)
v_cndmask_b32 v46, -1, 0, s[58:59]                 // mask = (diff < 129) ? 0 : -1
v_and_b32 v44, v44, v46                            // mask scale vgpr (reuse A/B mask, subIterK=1)
v_and_b32 v45, v45, v46                            // mask scale vgpr (reuse A/B mask, subIterK=1)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[28:35], acc[0:3], v44, v45 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=1] * B[0,K=1]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[20:27], v[36:43], acc[4:7], v44, v45 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=1] * B[1,K=1]
s_mov_b32 s57, 0x100                               // stage literal 256 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s57              // LoopCounter LE 256?
s_cbranch_scc1 label_SkipTailLoopL                 // early-exit tail after subIterK=1 (no valid K left)
/* partition=0 subIterK=3 */
ds_read_b128 v[20:23], v3 offset:4096              // SubtileA[0, 2] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:4096              // SubtileA[0, 2] subIterK=0 read=1
ds_read_b128 v[28:31], v9 offset:8192              // SubtileB[0, 2] subIterK=0 read=0
ds_read_b128 v[32:35], v11 offset:8192             // SubtileB[0, 2] subIterK=0 read=1
ds_read_b128 v[36:39], v9 offset:10240             // SubtileB[1, 2] subIterK=0 read=0
ds_read_b128 v[40:43], v11 offset:10240            // SubtileB[1, 2] subIterK=0 read=1
ds_read_b32 v44, v15 offset:256                    // scaleMXSA[group0,K=2]: load 4B from LDS
ds_read_b32 v45, v18 offset:256                    // scaleMXSB[group0,K=2]: load 4B from LDS
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
v_perm_b32 v44, v44, v44, v14                      // scaleMXSA[group0]: start-parity byte fix-up
s_mov_b32 s57, 0x101                               // stage literal 257 (non-inline)
v_cmp_lt_i32 s[58:59], v48, s57                    // mask: diff < 257 (laneK_2 >= rem)
v_cndmask_b32 v46, -1, 0, s[58:59]                 // mask = (diff < 257) ? 0 : -1
v_and_b32 v44, v44, v46                            // mask scale vgpr (reuse A/B mask, subIterK=2)
v_and_b32 v45, v45, v46                            // mask scale vgpr (reuse A/B mask, subIterK=2)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[28:35], acc[0:3], v44, v45 op_sel:[0,0] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=2] * B[0,K=2]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[20:27], v[36:43], acc[4:7], v44, v45 op_sel:[0,1] op_sel_hi:[0,0] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=2] * B[1,K=2]
s_mov_b32 s57, 0x180                               // stage literal 384 (non-inline) for cmp src1
s_cmp_le_u32 s[sgprLoopCounterL], s57              // LoopCounter LE 384?
s_cbranch_scc1 label_SkipTailLoopL                 // early-exit tail after subIterK=2 (no valid K left)
/* partition=0 subIterK=4 */
ds_read_b128 v[20:23], v3 offset:6144              // SubtileA[0, 3] subIterK=0 read=0
ds_read_b128 v[24:27], v5 offset:6144              // SubtileA[0, 3] subIterK=0 read=1
ds_read_b128 v[28:31], v9 offset:12288             // SubtileB[0, 3] subIterK=0 read=0
ds_read_b128 v[32:35], v11 offset:12288            // SubtileB[0, 3] subIterK=0 read=1
ds_read_b128 v[36:39], v9 offset:14336             // SubtileB[1, 3] subIterK=0 read=0
ds_read_b128 v[40:43], v11 offset:14336            // SubtileB[1, 3] subIterK=0 read=1
s_waitcnt lgkmcnt(0)                               // Wait for LR to complete
s_mov_b32 s57, 0x181                               // stage literal 385 (non-inline)
v_cmp_lt_i32 s[58:59], v48, s57                    // mask: diff < 385 (laneK_3 >= rem)
v_cndmask_b32 v46, -1, 0, s[58:59]                 // mask = (diff < 385) ? 0 : -1
v_and_b32 v44, v44, v46                            // mask scale vgpr (reuse A/B mask, subIterK=3)
v_and_b32 v45, v45, v46                            // mask scale vgpr (reuse A/B mask, subIterK=3)
s_nop 1                                            // VALU scale write -> MFMA scale read: 2 wait states
v_mfma_scale_f32_16x16x128_f8f6f4 acc[0:3], v[20:27], v[28:35], acc[0:3], v44, v45 op_sel:[0,0] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,0] += A[0,K=3] * B[0,K=3]
v_mfma_scale_f32_16x16x128_f8f6f4 acc[4:7], v[20:27], v[36:43], acc[4:7], v44, v45 op_sel:[0,1] op_sel_hi:[1,1] cbsz:0 blgp:0 // MFMA C[0,1] += A[0,K=3] * B[1,K=3]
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
.set sgprSubtileMGuard, 60
.set sgprSubtileNGuard, 61
/*  ===============================================================  */
/*  =================== Start of post-loop code ===================  */
/*  ===============================================================  */
/* ValuC range: [4-12),  */
.set vgprValuC, 4
label_Summation_End_6:
.set sgprLoopCounterL, UNDEF
.set sgprOrigLoopCounter, UNDEF
.set sgprSrdA, UNDEF
.set sgprSrdB, UNDEF
.set sgprSrdMXSA, UNDEF
.set sgprSrdMXSB, UNDEF
/* load store sgprs */
.set sgprAddressScaleA, 76
.set sgprAddressScaleB, 78
.set sgprAddressScaleAlphaVec, 80
.set sgprAddressBias, 82
.set sgprBiasType, 84
.set sgprBiasStride, 85
.set sgpractivationAlpha, 86
.set sgpractivationBeta, 87
.set sgprActivationType, 88
/* Check if custom structure pointer is null */
s_and_b32 s8, s[sgprArgType], 0xff                 // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s8, 2                                 // ArgType == 2 ?
s_cbranch_scc1 label_LoadExternalEpilogueStruct    // branch if ArgType == 2
s_load_dwordx8 s[76:83], s[sgprKernArgAddress:sgprKernArgAddress+1], 160 // 160
s_load_dwordx4 s[84:87], s[sgprKernArgAddress:sgprKernArgAddress+1], 192 // 192
s_load_dword s88, s[sgprKernArgAddress:sgprKernArgAddress+1], 208 // 208
s_branch label_LoadExternalEpilogueStructEnd
label_LoadExternalEpilogueStruct:
s_load_dwordx4 s[76:79], s[sgprKernArgAddress:sgprKernArgAddress+1], 184 // 184
s_load_dwordx4 s[80:83], s[sgprKernArgAddress:sgprKernArgAddress+1], 216 // 216
s_load_dwordx2 s[84:85], s[sgprKernArgAddress:sgprKernArgAddress+1], 232 // 232
s_load_dwordx2 s[86:87], s[sgprKernArgAddress:sgprKernArgAddress+1], 256 // 256
s_load_dword s88, s[sgprKernArgAddress:sgprKernArgAddress+1], 264 // 264
label_LoadExternalEpilogueStructEnd:
.set sgprSrdC, 64
.set sgprSrdD, 12
.set sgprSrdScaleAlphaVec, 92
.set sgprSrdBias, 96

/* Mapping of Acc register -> C Vgpr register */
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
s_cmp_eq_u32 s[sgprskTiles], 1                     // split == 1 ?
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

s_and_b32 s59, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s59, 3                                // ArgType == 3 for General Batched GEMM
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
s_and_b32 s59, s[sgprArgType], 0xff                // mask ArgType domain (bits 8+ are internal flags)
s_cmp_eq_u32 s59, 3                                // ArgType == 3 for General Batched GEMM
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
s_cmp_eq_u32 s[sgprskTiles], 1                     // split == 1 ?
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
v_lshrrev_b32 v6, 6, v[vgprSerial]                 // 6 = Serial / 64
v_lshrrev_b32 v7, 0, v6                            // 7 = 6 / 1
v_lshlrev_b32 v2, 5, v7                            // wave coordination offset 1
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
s_mul_i32 s8, 32, s[sgprWorkGroup1]                // wgp1 * MT1
v_add_u32 v2, s8, v2                               // coord 1 = (tid0%MI_m) + waveG1*MIB_n + MT1*SG1

/******************************************/
/* Global Write Elements                  */
/******************************************/
s_waitcnt lgkmcnt(0)                               // wait for 52 bytes of kern args.
s_cmp_eq_u64 s[sgprAddressFlags:sgprAddressFlags+1], 0x0 // Check for synchronizer
s_cbranch_scc0 label_GSU                           // Branch to stream-k store code
s_cmp_eq_u32 s[sgprskTiles], 1                     // split == 1 ?
s_cbranch_scc1 label_GSU                           // branch if split == 1
label_GW_B0:
// GSU0 reduction (deferred)
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s62, label_GW_B0_Deferred, 4             // target branch offset
s_add_u32 s8, s8, s62                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_B0_Deferred
/* ============================================================ */
/*  GSU0 reduction block deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_Deferred_Return:
// GSU0 done, skip to end
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_KernelEnd, 4                  // target branch offset
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_KernelEnd
label_GSU:
.set sgprAddressScaleA, 76
.set sgprAddressScaleB, 78
.set sgprAddressScaleAlphaVec, 80
.set sgprSrdScaleAlphaVec, 92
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
s_add_u32 s62, s[sgprWorkGroup2], 0x1
s_mul_i32 s62, s[sgprBiasStride], s62              // stride * (wg+1)
s_cmp_eq_u32 s62, 0                                // bias stride = 0?
s_cselect_b32 s62, s[sgprSizeI], s62
s_mov_b64 s[sgprSrdBias+0:sgprSrdBias+0+1], s[sgprAddressBias+0:sgprAddressBias+0+1] // init SRD base address
s_mov_b32 s[sgprSrdBias+3], Srd127_96              // Set bits 127_96 in post-loop SRD
s_cmp_eq_u64 s[sgprAddressBias+0:sgprAddressBias+0+1], 0 // AddressBias == 0 (null) ?
s_cselect_b32 s[sgprSrdBias+2], 0, s62             // num_records = (Address == 0) ? 0 : len

label_Load_Biasf32_0:
s_cmpk_lg_u32 s[sgprBiasType], 0                   // BiasType != 0
s_cbranch_scc1 label_Load_Biasbf16_0               // Branch if true

/******************************************/
/* Read vector to LDS                     */
/******************************************/
s_mul_i32 s62, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v10, s62, v[vgprSerial]                  // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x4, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s62, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v8, s62, v10                             // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v8, 0x2, v8                          // Global bias address scaled by BPE
v_lshlrev_b32 v9, 0x2, v10                         // Global scaleAlpha address scaled by BPE
s_mul_i32 s62, 32, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v10, s62, v[vgprSerial]                  // coord 1 = wgp1 * MT1 + thread offset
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
s_mul_i32 s62, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_add_u32 v10, s62, v[vgprSerial]                  // coord 0 = wgp0 * MT0 + thread offset
s_mul_i32 s[sgprSrdBias+2], 0x2, s[sgprSrdBias+2]  // scaled by BPE
s_mul_i32 s62, s[sgprBiasStride], s[sgprWorkGroup2] // Stride * WG
v_add_u32 v8, s62, v10                             // coord 0 = wgp0 * MT0 + thread offset + Stride * WG
v_lshlrev_b32 v8, 0x1, v8                          // Global bias address scaled by BPE
v_lshlrev_b32 v9, 0x2, v10                         // Global scaleAlpha address scaled by BPE
s_mul_i32 s62, 32, s[sgprWorkGroup1]               // wgp1 * MT1
v_add_u32 v10, s62, v[vgprSerial]                  // coord 1 = wgp1 * MT1 + thread offset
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
v_mul_f32 v6, v6, s9
s_nop 0                                            // 1 wait states
s_mov_b32 s62, s[sgprAlpha]                        // Save alpha value
v_readfirstlane_b32 s[sgprAlpha], v6               // Update Alpha
s_cmp_eq_u32 s[sgprStreamKLocalStart], 0           // does wg start tile?
s_cbranch_scc1 label_NoBranch_7                    // Only branch on scc0
s_getpc_b64 s[78:79]                               // addr of next instr
s_add_i32 s80, label_SK_Partials_1, 4              // target branch offset
s_add_u32 s78, s78, s80                            // add target branch offset
s_addc_u32 s79, s79, 0                             // add high and carry
s_setpc_b64 s[78:79]                               // branch to label_SK_Partials_1
label_NoBranch_7:
s_cmp_eq_u32 s[sgprStreamKLocalEnd], s[sgprItersPerTile] // does wg finish tile?
s_cbranch_scc1 label_SK_Store                      // Branch if started and finished tile, go to regular store code
s_add_u32 s8, s[sgprPersistentWorkGroupIndex], 1   // input partial tile index
s_mul_hi_u32 s75, s[sgprPersistentIterationEnd], s[sgprMagicNumberItersPerTile] // s_magic mul, div alg 2
s_lshr_b32 s76, s[sgprMagicShiftItersPerTile], 31  // tmpS = extract abit
s_mul_i32 s74, s[sgprPersistentIterationEnd], s76  // s_magic mul, div alg 2
s_add_u32 s74, s74, s75
s_and_b32 s76, s[sgprMagicShiftItersPerTile], 2147483647 // tmpS = remove abit to final shift
s_lshr_b32 s74, s74, s76                           // sMagicDiv Alg 2
s_mul_i32 s74, s74, s[sgprItersPerTile]            // start iteration of partial tile
s_sub_u32 s9, s[sgprPersistentIterationEnd], s74   // calc iterations completed by this WG
label_SK_Fixup:
s_lshl_b32 s74, s8, 2                              // flag offset based on physical partial slot
s_waitcnt vmcnt(0)                                 // acquire: drain before reading partials
v_mov_b32 v19, 0                                   // zero vaddr offset
s_mov_b64 s[92:93], s[sgprAddressFlags:sgprAddressFlags+1]
s_mov_b32 s94, BufferOOB
s_mov_b32 s95, Srd127_96
buffer_load_dword v11, v19, s[92:95], s74 offen offset:0 sc0 sc1 // acquire: get flag (VMEM)
s_waitcnt vmcnt(0)                                 // acquire: wait VMEM flag load
v_readfirstlane_b32 s76, v11                       // move VMEM flag to SGPR for compare
s_cmp_eq_u32 s76, 1                                // check if ready
s_cbranch_scc0 label_SK_Fixup                      // if flag not set, wait and check again
s_waitcnt vmcnt(0)                                 // acquire: drain before reading partials
s_barrier                                          // wait for all workgroups before resetting flag
v_readfirstlane_b32 s76, v[vgprSerial]             // Wave 0 updates flags
s_cmp_eq_u32 s76, 0                                // Check for wave 0
s_cbranch_scc0 label_SK_SkipFlagReset              // Skip flag reset
v_mov_b32 v11, s76                                 // move flag value to vgpr
v_mov_b32 v19, 0                                   // zero vaddr offset
s_mov_b64 s[92:93], s[sgprAddressFlags:sgprAddressFlags+1]
s_mov_b32 s94, BufferOOB
s_mov_b32 s95, Srd127_96
s_sub_u32 s78, 0, exec_lo
s_subb_u32 s79, 0, exec_hi
s_and_saveexec_b64 s[78:79], s[78:79]
buffer_store_dword v11, v19, s[92:95], s74 offen offset:0 sc0 sc1 // reset flag
s_waitcnt vmcnt(0)                                 // release: wait for partials stores before flag
s_mov_b64 exec, s[78:79]
label_SK_SkipFlagReset:
label_Fixup_E0:
// jump to deferred fixup block
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_Fixup_E0_Deferred, 4          // target branch offset
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_Fixup_E0_Deferred
/* ============================================================ */
/*  Fixup block deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_Fixup_E0_Deferred_Return:
s_mul_i32 s63, s[sgprskTiles], s[sgprItersPerTile]
s_mul_i32 s68, s[sgprSKItersPerWG], s[sgprskGrid]
s_sub_u32 s63, s63, s68                            // skTiles * ItersPerTile - SKItersPerWG * skGrid
s_bitcmp1_b32 s[sgprMagicShiftItersPerTile], 29    // USO on? (bit 29 of MagicShiftItersPerTile); off -> historical global peer size
s_cbranch_scc0 label_SK_PeerGlobal                 // USO off -> historical global mapping
s_cmp_eq_u32 s[sgprskTiles], 0                     // skTiles == 0?
s_cbranch_scc1 label_SK_PeerNoTiles                // global peer size
v_cvt_f32_u32 v19, s[sgprskTiles]                  // skGrid % skTiles
v_rcp_iflag_f32 v19, v19                           // skGrid % skTiles
v_mov_b32 v20, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v19, v20, v19                            // 2^32 / divisor
v_cvt_u32_f32 v19, v19                             // skGrid % skTiles
v_mul_lo_u32 v20, v19, s[sgprskTiles]              // refine 2^32 / divisor
v_sub_u32 v20, 0, v20                              // refine 2^32 / divisor
v_mul_hi_u32 v20, v19, v20                         // refine 2^32 / divisor
v_add_u32 v19, v19, v20                            // refine 2^32 / divisor
v_mul_hi_u32 v19, s[sgprskGrid], v19               // skGrid % skTiles
v_mul_lo_u32 v20, v19, s[sgprskTiles]              // skGrid % skTiles
v_sub_u32 v20, s[sgprskGrid], v20                  // skGrid % skTiles
v_cmpx_ge_u32 exec, v20, s[sgprskTiles]            // remainder >= divisor?
v_add_u32 v19, 1, v19                              // quotient + 1
v_sub_u32 v20, v20, s[sgprskTiles]                 // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v20, s[sgprskTiles]            // remainder >= divisor?
v_add_u32 v19, 1, v19                              // quotient + 1
v_sub_u32 v20, v20, s[sgprskTiles]                 // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s68, v19                       // quotient
v_readfirstlane_b32 s68, v20                       // remainder
s_cmp_eq_u32 s68, 0                                // skGrid % skTiles == 0?
s_cbranch_scc0 label_SK_PeerGlobal                 // ragged -> global peer
label_SK_PeerPerTile:
v_cvt_f32_u32 v19, s[sgprskTiles]                  // F = skGrid / skTiles
v_rcp_iflag_f32 v19, v19                           // F = skGrid / skTiles
v_mov_b32 v20, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v19, v20, v19                            // 2^32 / divisor
v_cvt_u32_f32 v19, v19                             // F = skGrid / skTiles
v_mul_lo_u32 v20, v19, s[sgprskTiles]              // refine 2^32 / divisor
v_sub_u32 v20, 0, v20                              // refine 2^32 / divisor
v_mul_hi_u32 v20, v19, v20                         // refine 2^32 / divisor
v_add_u32 v19, v19, v20                            // refine 2^32 / divisor
v_mul_hi_u32 v19, s[sgprskGrid], v19               // F = skGrid / skTiles
v_mul_lo_u32 v20, v19, s[sgprskTiles]              // F = skGrid / skTiles
v_sub_u32 v20, s[sgprskGrid], v20                  // F = skGrid / skTiles
v_cmpx_ge_u32 exec, v20, s[sgprskTiles]            // remainder >= divisor?
v_add_u32 v19, 1, v19                              // quotient + 1
v_sub_u32 v20, v20, s[sgprskTiles]                 // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v20, s[sgprskTiles]            // remainder >= divisor?
v_add_u32 v19, 1, v19                              // quotient + 1
v_sub_u32 v20, v20, s[sgprskTiles]                 // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s68, v19                       // quotient
s_mov_b32 s63, s68                                 // F = skGrid / skTiles
v_cvt_f32_u32 v19, s63                             // s = cta % F
v_rcp_iflag_f32 v19, v19                           // s = cta % F
v_mov_b32 v20, 0x4f7ffffe                          // 2^32 - 512
v_mul_f32 v19, v20, v19                            // 2^32 / divisor
v_cvt_u32_f32 v19, v19                             // s = cta % F
v_mul_lo_u32 v20, v19, s63                         // refine 2^32 / divisor
v_sub_u32 v20, 0, v20                              // refine 2^32 / divisor
v_mul_hi_u32 v20, v19, v20                         // refine 2^32 / divisor
v_add_u32 v19, v19, v20                            // refine 2^32 / divisor
v_mul_hi_u32 v19, s8, v19                          // s = cta % F
v_mul_lo_u32 v20, v19, s63                         // s = cta % F
v_sub_u32 v20, s8, v20                             // s = cta % F
v_cmpx_ge_u32 exec, v20, s63                       // remainder >= divisor?
v_add_u32 v19, 1, v19                              // quotient + 1
v_sub_u32 v20, v20, s63                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_cmpx_ge_u32 exec, v20, s63                       // remainder >= divisor?
v_add_u32 v19, 1, v19                              // quotient + 1
v_sub_u32 v20, v20, s63                            // remainder - divisor
s_mov_b64 exec, -1                                 // Reset exec
v_readfirstlane_b32 s68, v19                       // quotient
v_readfirstlane_b32 s68, v20                       // remainder
s_mul_i32 s63, s63, s[sgprSKItersPerWG]            // F * SKItersPerWG
s_sub_u32 s63, s[sgprItersPerTile], s63            // remI = ItersPerTile - F*W
s_cmp_lt_u32 s68, s63                              // s < remI?
s_cselect_b32 s68, 1, 0                            // extra iter within tile
s_add_u32 s68, s[sgprSKItersPerWG], s68            // chunk = W + (s < remI)
s_branch label_SK_PeerDone                         // skip global peer
label_SK_PeerNoTiles:
label_SK_PeerGlobal:
s_add_u32 s68, s[sgprSKItersPerWG], 1              // Add extra iter
s_cmp_lt_u32 s8, s63                               // Check if next WG had an extra iteration
s_cselect_b32 s68, s68, s[sgprSKItersPerWG]        // Select correct number of iterations for next WG
label_SK_PeerDone:
s_add_u32 s9, s9, s68                              // next partial tile iteration
s_add_u32 s8, s8, 1                                // next partial tile index
s_cmp_lt_u32 s9, s[sgprItersPerTile]               // done loading partial tiles?
s_cbranch_scc1 label_SK_Fixup                      // Branch to continue fixup loop
label_SK_Store:
s_cmpk_eq_u32 s[sgprBeta], 0                       // Beta == 0
s_cbranch_scc0 label_GW_B1_GSU1                    // Branch if Beta is not zero

label_GW_B0_GSU1:
label_GW_B0_FD0_GSU1:

/* Edge/NonEdge store path check (M): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s74, 15, s[sgprSizeI]                    // s74 = s[sgprSizeI] % 16
s_add_u32 s75, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s75                // wg0 >= nwg0-1 ?
s_cselect_b32 s74, s74, 0                          // myRem = last WG ? rem : 0
s_and_b32 s74, s74, 7                              // myRem % 8 (subtile alignment check)
s_cmpk_gt_u32 s74, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B0_FD0_VW4_GSU1_Else       // jump to edge if not subtile-aligned

/* Edge/NonEdge store path check (N (isSize1)): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s74, 31, s[sgprSizeJ]                    // s74 = s[sgprSizeJ] % 32
s_add_u32 s75, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s75                // wg1 >= nwg1-1 ?
s_cselect_b32 s74, s74, 0                          // myRem = last WG ? rem : 0
s_and_b32 s74, s74, 0                              // myRem % 1 (subtile alignment check)
s_cmpk_gt_u32 s74, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B0_FD0_VW4_GSU1_Then       // jump to edge if not subtile-aligned
label_GW_B0_FD0_VW4_GSU1_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=2 */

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
/* N-guard: numValid16NBlocks = min(max(validN-waveBaseN,0), waveSpanN=32) >> 4 */
s_mul_i32 s[sgprSubtileNGuard], s[sgprWorkGroup1], 32 // WG1 * MT1
s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], s[sgprSubtileNGuard] // validN = SizeJ - WG1*MT1
s_sub_u32 s9, s[sgprSubtileNGuard], 32             // validN_wave - waveSpanN; SCC=1 if validN_wave < waveSpanN
s_cselect_b32 s[sgprSubtileNGuard], s[sgprSubtileNGuard], 32 // min(validN_wave, waveSpanN)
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
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_12              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_12:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_12              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_12              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_12:
label_align8_n_done_12:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_6:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_6      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_6  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_13              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_13:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_13              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_13              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_13:
label_align8_n_done_13:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_6:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_6:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_5
label_Activation_Gelu_5:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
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
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+24]          // k1 * x
v_fma_f32 v6, v[vgprValuC+24], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+24], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+24], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+24], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+25]          // k1 * x
v_fma_f32 v6, v[vgprValuC+25], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+25], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+25], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+25], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+26]          // k1 * x
v_fma_f32 v6, v[vgprValuC+26], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+26], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+26], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+26], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+27]          // k1 * x
v_fma_f32 v6, v[vgprValuC+27], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+27], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+27], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+27], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_14              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_14:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_14              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_14              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_14:
label_align8_n_done_14:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_7:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_7      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_7  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_15              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_15:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_15              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_15              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_15:
label_align8_n_done_15:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_7:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_7:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_5
label_Activation_Relu_5:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_max_f32 v[vgprValuC+20], v[vgprValuC+20], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+21], v[vgprValuC+21], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+22], v[vgprValuC+22], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+23], v[vgprValuC+23], 0      // x = max(0, x)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_max_f32 v[vgprValuC+24], v[vgprValuC+24], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+25], v[vgprValuC+25], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+26], v[vgprValuC+26], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+27], v[vgprValuC+27], 0      // x = max(0, x)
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_16              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_16:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_16              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_16              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_16:
label_align8_n_done_16:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_8:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_8      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_8  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_17              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_17:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_17              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_17              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_17:
label_align8_n_done_17:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_8:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_8:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_5
label_Activation_Sigmoid_5:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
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
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_mul_f32 v[vgprValuC+24], 0xbfb8aa3b, v[vgprValuC+24] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+24], v[vgprValuC+24]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+24], 1.0, v[vgprValuC+24]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+24], v[vgprValuC+24]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+25], 0xbfb8aa3b, v[vgprValuC+25] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+25], v[vgprValuC+25]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+25], 1.0, v[vgprValuC+25]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+25], v[vgprValuC+25]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+26], 0xbfb8aa3b, v[vgprValuC+26] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+26], v[vgprValuC+26]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+26], 1.0, v[vgprValuC+26]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+26], v[vgprValuC+26]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+27], 0xbfb8aa3b, v[vgprValuC+27] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+27], v[vgprValuC+27]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+27], 1.0, v[vgprValuC+27]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+27], v[vgprValuC+27]         // 1 / (1 + exp(-x))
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_18              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_18:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_18              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_18              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_18:
label_align8_n_done_18:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_9:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_9      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_9  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_19              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_19:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_19              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_19              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_19:
label_align8_n_done_19:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_9:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_9:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_5
label_Activation_Silu_5:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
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
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+24] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+24], v[vgprValuC+24], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+25] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+25], v[vgprValuC+25], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+26] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+26], v[vgprValuC+26], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+27] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+27], v[vgprValuC+27], v6     // x / (1 + exp(-x))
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_20              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_20:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_20              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_20              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_20:
label_align8_n_done_20:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_10:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_10     // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_10 // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_21              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_21:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_21              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_21              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_21:
label_align8_n_done_21:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_10:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_10:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_5
label_Activation_Clamp_5:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0)                               // dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_min_f32 v[vgprValuC+20], s[sgpractivationBeta], v[vgprValuC+20] // min(x, beta)
v_max_f32 v[vgprValuC+20], s[sgpractivationAlpha], v[vgprValuC+20] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+21], s[sgpractivationBeta], v[vgprValuC+21] // min(x, beta)
v_max_f32 v[vgprValuC+21], s[sgpractivationAlpha], v[vgprValuC+21] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+22], s[sgpractivationBeta], v[vgprValuC+22] // min(x, beta)
v_max_f32 v[vgprValuC+22], s[sgpractivationAlpha], v[vgprValuC+22] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+23], s[sgpractivationBeta], v[vgprValuC+23] // min(x, beta)
v_max_f32 v[vgprValuC+23], s[sgpractivationAlpha], v[vgprValuC+23] // max(alpha, min(x, beta))
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_min_f32 v[vgprValuC+24], s[sgpractivationBeta], v[vgprValuC+24] // min(x, beta)
v_max_f32 v[vgprValuC+24], s[sgpractivationAlpha], v[vgprValuC+24] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+25], s[sgpractivationBeta], v[vgprValuC+25] // min(x, beta)
v_max_f32 v[vgprValuC+25], s[sgpractivationAlpha], v[vgprValuC+25] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+26], s[sgpractivationBeta], v[vgprValuC+26] // min(x, beta)
v_max_f32 v[vgprValuC+26], s[sgpractivationAlpha], v[vgprValuC+26] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+27], s[sgpractivationBeta], v[vgprValuC+27] // min(x, beta)
v_max_f32 v[vgprValuC+27], s[sgpractivationAlpha], v[vgprValuC+27] // max(alpha, min(x, beta))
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_22              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_22:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_22              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_22              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_22:
label_align8_n_done_22:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_11:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_11     // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_11 // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_23              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_23:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_23              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_23              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_23:
label_align8_n_done_23:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_11:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_11:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_5:
s_branch label_GW_End_1                            // jump to end
label_GW_B0_FD0_VW4_GSU1_NonEdgeEnd:
label_GW_B0_FD0_VW4_GSU1_Then:
// edge store (deferred)
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B0_FD0_VW4_Then_Deferred_1, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_5             // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_1
label_ThenDeferredDir_5:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_1
/* ============================================================ */
/*  Edge store B0 FD0 VW4 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW4_Then_Deferred_Return_1:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s63, label_GW_End_1, 4                   // target branch offset
s_cmp_ge_i32 s63, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_5       // jump when positive
s_abs_i32 s63, s63                                 // abs offset
s_sub_u32 s8, s8, s63                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_1
label_ThenDeferredReturnDir_5:
s_add_u32 s8, s8, s63                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_1
label_GW_B0_FD0_VW4_GSU1_Else:
label_GW_B0_FD0_VW1_GSU1_Else:
label_GW_B0_FD0_VW1_GSU1_Then:
// edge store (deferred)
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B0_FD0_VW1_Then_Deferred_1, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_4             // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_1
label_ThenDeferredDir_4:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_1
/* ============================================================ */
/*  Edge store B0 FD0 VW1 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW1_Then_Deferred_Return_1:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s63, label_GW_End_1, 4                   // target branch offset
s_cmp_ge_i32 s63, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_4       // jump when positive
s_abs_i32 s63, s63                                 // abs offset
s_sub_u32 s8, s8, s63                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_1
label_ThenDeferredReturnDir_4:
s_add_u32 s8, s8, s63                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_1
label_GW_B1_GSU1:
label_GW_B1_FD0_GSU1:

/* Edge/NonEdge store path check (M): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s74, 15, s[sgprSizeI]                    // s74 = s[sgprSizeI] % 16
s_add_u32 s75, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s75                // wg0 >= nwg0-1 ?
s_cselect_b32 s74, s74, 0                          // myRem = last WG ? rem : 0
s_and_b32 s74, s74, 7                              // myRem % 8 (subtile alignment check)
s_cmpk_gt_u32 s74, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B1_FD0_VW4_GSU1_Else       // jump to edge if not subtile-aligned

/* Edge/NonEdge store path check (N (isSize1)): subtile-aligned remainder -> NonEdge paired store; unaligned -> Edge scalar store */
s_and_b32 s74, 31, s[sgprSizeJ]                    // s74 = s[sgprSizeJ] % 32
s_add_u32 s75, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s75                // wg1 >= nwg1-1 ?
s_cselect_b32 s74, s74, 0                          // myRem = last WG ? rem : 0
s_and_b32 s74, s74, 0                              // myRem % 1 (subtile alignment check)
s_cmpk_gt_u32 s74, 0                               // not subtile-aligned → edge
s_cbranch_scc1 label_GW_B1_FD0_VW4_GSU1_Then       // jump to edge if not subtile-aligned
label_GW_B1_FD0_VW4_GSU1_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=2 */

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
/* N-guard: numValid16NBlocks = min(max(validN-waveBaseN,0), waveSpanN=32) >> 4 */
s_mul_i32 s[sgprSubtileNGuard], s[sgprWorkGroup1], 32 // WG1 * MT1
s_sub_u32 s[sgprSubtileNGuard], s[sgprSizeJ], s[sgprSubtileNGuard] // validN = SizeJ - WG1*MT1
s_sub_u32 s9, s[sgprSubtileNGuard], 32             // validN_wave - waveSpanN; SCC=1 if validN_wave < waveSpanN
s_cselect_b32 s[sgprSubtileNGuard], s[sgprSubtileNGuard], 32 // min(validN_wave, waveSpanN)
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
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // subtile C load: clamped > 16?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s74, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[40:41], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0), vmcnt(1)                     // vlcnt(1) = 2 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias

s_waitcnt vmcnt(0)                                 // vlcnt(0) = 2 - 2 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done                 // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done                 // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full                 // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full:
label_align8_n_done:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end        // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end    // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_1               // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_1:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_1               // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_1               // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_1:
label_align8_n_done_1:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_2
label_Activation_Gelu_Beta_2:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // subtile C load: clamped > 16?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s74, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[40:41], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0), vmcnt(1)                     // vlcnt(1) = 2 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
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

s_waitcnt vmcnt(0)                                 // vlcnt(0) = 2 - 2 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+24]          // k1 * x
v_fma_f32 v6, v[vgprValuC+24], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+24], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+24], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+24], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+25]          // k1 * x
v_fma_f32 v6, v[vgprValuC+25], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+25], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+25], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+25], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+26]          // k1 * x
v_fma_f32 v6, v[vgprValuC+26], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+26], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+26], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+26], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_mul_f32 v6, 0x3d372713, v[vgprValuC+27]          // k1 * x
v_fma_f32 v6, v[vgprValuC+27], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+27], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+27], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+27], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_2               // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_2:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_2               // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_2               // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_2:
label_align8_n_done_2:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_1:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_1      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_1  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_3               // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_3:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_3               // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_3               // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_3:
label_align8_n_done_3:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_1:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_1:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_2
label_Activation_Relu_Beta_2:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // subtile C load: clamped > 16?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s74, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[40:41], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0), vmcnt(1)                     // vlcnt(1) = 2 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_max_f32 v[vgprValuC+20], v[vgprValuC+20], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+21], v[vgprValuC+21], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+22], v[vgprValuC+22], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+23], v[vgprValuC+23], 0      // x = max(0, x)

s_waitcnt vmcnt(0)                                 // vlcnt(0) = 2 - 2 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_max_f32 v[vgprValuC+24], v[vgprValuC+24], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+25], v[vgprValuC+25], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+26], v[vgprValuC+26], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+27], v[vgprValuC+27], 0      // x = max(0, x)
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_4               // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_4:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_4               // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_4               // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_4:
label_align8_n_done_4:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_2:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_2      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_2  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_5               // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_5:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_5               // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_5               // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_5:
label_align8_n_done_5:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_2:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_2:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_2
label_Activation_Sigmoid_Beta_2:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // subtile C load: clamped > 16?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s74, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[40:41], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0), vmcnt(1)                     // vlcnt(1) = 2 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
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

s_waitcnt vmcnt(0)                                 // vlcnt(0) = 2 - 2 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_mul_f32 v[vgprValuC+24], 0xbfb8aa3b, v[vgprValuC+24] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+24], v[vgprValuC+24]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+24], 1.0, v[vgprValuC+24]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+24], v[vgprValuC+24]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+25], 0xbfb8aa3b, v[vgprValuC+25] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+25], v[vgprValuC+25]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+25], 1.0, v[vgprValuC+25]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+25], v[vgprValuC+25]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+26], 0xbfb8aa3b, v[vgprValuC+26] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+26], v[vgprValuC+26]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+26], 1.0, v[vgprValuC+26]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+26], v[vgprValuC+26]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+27], 0xbfb8aa3b, v[vgprValuC+27] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+27], v[vgprValuC+27]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+27], 1.0, v[vgprValuC+27]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+27], v[vgprValuC+27]         // 1 / (1 + exp(-x))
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_6               // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_6:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_6               // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_6               // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_6:
label_align8_n_done_6:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_3:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_3      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_3  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_7               // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_7:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_7               // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_7               // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_7:
label_align8_n_done_7:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_3:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_3:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_2
label_Activation_Silu_Beta_2:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // subtile C load: clamped > 16?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s74, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[40:41], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0), vmcnt(1)                     // vlcnt(1) = 2 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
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

s_waitcnt vmcnt(0)                                 // vlcnt(0) = 2 - 2 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+24] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+24], v[vgprValuC+24], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+25] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+25], v[vgprValuC+25], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+26] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+26], v[vgprValuC+26], v6     // x / (1 + exp(-x))
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+27] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+27], v[vgprValuC+27], v6     // x / (1 + exp(-x))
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_8               // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_8:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_8               // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_8               // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_8:
label_align8_n_done_8:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_4:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_4      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_4  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_9               // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_9:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_9               // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_9               // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_9:
label_align8_n_done_9:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_4:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_4:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_2
label_Activation_Clamp_Beta_2:
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Beta Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_add_lshl_u32 v19, v3, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 0              // subtile C load: clamped > 0?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
buffer_load_dwordx2 v[22:23], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v20, v1, s74
v_lshlrev_b32 v20, 0x2, v20                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v20 offset:0                // load Bias
ds_read_b128 v[36:39], v20 offset:256              // load scaleAlpha
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // subtile C load: clamped > 16?
s_cselect_b32 s[sgprSrdC+2], BufferOOB, 0          // SrdC+2 = BufferOOB if N valid, else 0
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // subtile C load: numMBlocks > d0=0?
s_cselect_b32 s[sgprSrdC+2], s[sgprSrdC+2], 0      // SrdC+2 = SrdC+2 if M valid, else 0 (AND with N result)
s_mul_i32 s74, s[sgprStrideC1J], 32                // scale StrideC *= numRows(16) * bpe
s_add_u32 s[sgprSrdC+0], s[sgprSrdC+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdC+1], s[sgprSrdC+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_load_dwordx2 v[40:41], v19, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
v_add_lshl_u32 v11, v5, v1, 1                      // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
s_mov_b32 s[sgprSrdC+2], BufferOOB                 // restore SrdC+2 after subtile NonEdge C-load OOB gating
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+24:vgprValuC+24+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+26:vgprValuC+26+1] op_sel_hi:[0,1,1] // *= alpha (pk)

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
s_mov_b32 s78, 0x0000ffff                          // select lanes 0-15, 32-47
s_mov_b32 s79, 0xffff0000
v_cndmask_b32 v12, v12, v16, s[78:79]              // restore original lane_id for selected lanes
v_lshlrev_b32 v16, 2, v12                          // partner_lane * 4 = ds_permute byte addr

/* 16bit dwordx4: pre-compute lane_group*8 row-byte correction */
v_and_b32 v17, 63, v[vgprSerial]                   // lane_id = Serial & (WS-1)
v_lshrrev_b32 v17, 4, v17                          // lane_group = lane_id >> 4
v_lshlrev_b32 v17, 3, v17                          // vgprLaneGroupDelta = lane_group * 8

s_waitcnt lgkmcnt(0), vmcnt(1)                     // vlcnt(1) = 2 - 1 (beta) vscnt(0) dscnt(0) = 2 - 1 (bias) - 1 (scaleAlphaVec) (interleaved)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v22 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v23 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_min_f32 v[vgprValuC+20], s[sgpractivationBeta], v[vgprValuC+20] // min(x, beta)
v_max_f32 v[vgprValuC+20], s[sgpractivationAlpha], v[vgprValuC+20] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+21], s[sgpractivationBeta], v[vgprValuC+21] // min(x, beta)
v_max_f32 v[vgprValuC+21], s[sgpractivationAlpha], v[vgprValuC+21] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+22], s[sgpractivationBeta], v[vgprValuC+22] // min(x, beta)
v_max_f32 v[vgprValuC+22], s[sgpractivationAlpha], v[vgprValuC+22] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+23], s[sgpractivationBeta], v[vgprValuC+23] // min(x, beta)
v_max_f32 v[vgprValuC+23], s[sgpractivationAlpha], v[vgprValuC+23] // max(alpha, min(x, beta))

s_waitcnt vmcnt(0)                                 // vlcnt(0) = 2 - 2 (beta) vscnt(0) (interleaved)
v_pk_mul_f32 v[vgprValuC+24:vgprValuC+24+1], v[36:37], v[vgprValuC+24:vgprValuC+24+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+26:vgprValuC+26+1], v[38:39], v[vgprValuC+26:vgprValuC+26+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+24], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v40 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+25], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+26], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v41 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+27], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+24:vgprValuC+24+1], v[32:33], v[vgprValuC+24:vgprValuC+24+1] // C += bias
v_pk_add_f32 v[vgprValuC+26:vgprValuC+26+1], v[34:35], v[vgprValuC+26:vgprValuC+26+1] // C += bias
v_min_f32 v[vgprValuC+24], s[sgpractivationBeta], v[vgprValuC+24] // min(x, beta)
v_max_f32 v[vgprValuC+24], s[sgpractivationAlpha], v[vgprValuC+24] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+25], s[sgpractivationBeta], v[vgprValuC+25] // min(x, beta)
v_max_f32 v[vgprValuC+25], s[sgpractivationAlpha], v[vgprValuC+25] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+26], s[sgpractivationBeta], v[vgprValuC+26] // min(x, beta)
v_max_f32 v[vgprValuC+26], s[sgpractivationAlpha], v[vgprValuC+26] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+27], s[sgpractivationBeta], v[vgprValuC+27] // min(x, beta)
v_max_f32 v[vgprValuC+27], s[sgpractivationAlpha], v[vgprValuC+27] // max(alpha, min(x, beta))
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
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+20], v[vgprValuC+21] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+22], v[vgprValuC+23] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_10              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_10:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // clamped > 16? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_10              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_10              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_10:
label_align8_n_done_10:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N0_end_5:  /// end of N group blockIdxN=0 (M cbranch target)
s_mul_i32 s74, s[sgprStrideD1J], 32                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
s_cmpk_gt_u32 s[sgprSubtileNGuard], 16             // quick-exit: clamped > 16? (OOB -> skip all stores)
s_cbranch_scc0 label_subtile_all_stores_end_5      // quick-exit: N OOB at blockIdxN=1, skip all remaining stores
s_cmpk_gt_u32 s[sgprSubtileMGuard], 0              // quick-exit: numValidMBlocks > 0? (OOB -> skip N group)
s_cbranch_scc0 label_subtile_skip_orphan_N1_end_5  // quick-exit: M OOB at blockIdxM=0, skip rest of N group

/* bf16 orphan subtile tt0=0: pack 4 M-rows (vc=0..3) at fixed N-col, store as 2x dwordx2 */

/* compute per-lane orphan vaddr = N_col_off + LG_M_off + wg0_M_off [+ wave offsets] */
v_and_b32 v14, 15, v[vgprSerial]                   // col_in_wave = lane_id & 15  (N-column index)
v_mul_lo_u32 v15, v14, s[sgprStrideD1J]            // col_in_wave * StrideD1J
v_lshlrev_b32 v14, 1, v15                          // N_col_off = col_in_wave * StrideD1J * 2
v_add_u32 v14, v14, v17                            // vaddr += LG_M_off (= vLGDelta = LG*4*bpe)
s_mul_i32 s74, s[sgprWorkGroup0], 32               // wg0_M_off = WorkGroup0 * MT0 * bpe
v_add_u32 v14, v14, s74                            // vaddr += wg0_M_off
v_cvt_pk_bf16_f32 v12, v[vgprValuC+24], v[vgprValuC+25] // M-row+0/+1 -> bf16
v_cvt_pk_bf16_f32 v13, v[vgprValuC+26], v[vgprValuC+27] // M-row+2/+3 -> bf16
s_nop 0                                            // delay after pk_bf16
s_mov_b64 s[74:75], -1                             // mask = full
s_cmpk_gt_u32 s[sgprSubtileMGuard], 1              // SubtileMGuard > 1? (block fully interior)
s_cbranch_scc1 label_align8_m_done_11              // interior M block -> mask stays -1
s_lshl_b32 s76, s8, 2                              // validM_wave * 4
s_sub_u32 s76, 64, s76                             // shiftAmt = 64 - validRows * scale
s_lshr_b64 s[74:75], -1, s76                       // M mask = -1 >> shiftAmt
label_align8_m_done_11:
s_cmpk_gt_u32 s[sgprSubtileNGuard], 32             // clamped > 32? (interior: all 16 cols valid)
s_cbranch_scc1 label_align8_n_done_11              // interior N block -> mask unchanged
s_and_b32 s76, s[sgprSubtileNGuard], 15            // partialN = clamped %% 16, SCC=1 if non-zero
s_cbranch_scc0 label_align8_n_full_11              // partialN==0 -> full 16-col block
s_lshl_b32 s76, 1, s76                             // 1 << partialN
s_sub_u32 s76, s76, 1                              // (1 << partialN) - 1
s_lshl_b32 s77, s76, 16                            // replicate to hi16
s_or_b32 s76, s76, s77                             // N mask word = lo16 | hi16
s_and_b32 s74, s74, s76                            // mask_lo &= N mask
s_and_b32 s75, s75, s76                            // mask_hi &= N mask
label_align8_n_full_11:
label_align8_n_done_11:
s_mov_b64 exec, s[74:75]                           // apply exec mask

/* buffer_store_b64: write 4 bf16 M-rows at fixed N-col (orphan subtile) */
buffer_store_dwordx2 v[12:13], v14, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // orphan tt0=0 vc=0..3: 4 consecutive M-rows at fixed N-col
s_mov_b64 exec, -1                                 // restore exec
label_subtile_skip_orphan_N1_end_5:  /// end of N group blockIdxN=1 (M cbranch target)
label_subtile_all_stores_end_5:  /// end of all subtile NonEdge D stores
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_Beta_2:
s_branch label_GW_End_1                            // jump to end
label_GW_B1_FD0_VW4_GSU1_NonEdgeEnd:
label_GW_B1_FD0_VW4_GSU1_Then:
// edge store (deferred)
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B1_FD0_VW4_Then_Deferred, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_3             // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred
label_ThenDeferredDir_3:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred
/* ============================================================ */
/*  Edge store B1 FD0 VW4 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B1_FD0_VW4_Then_Deferred_Return:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s63, label_GW_End_1, 4                   // target branch offset
s_cmp_ge_i32 s63, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_3       // jump when positive
s_abs_i32 s63, s63                                 // abs offset
s_sub_u32 s8, s8, s63                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_1
label_ThenDeferredReturnDir_3:
s_add_u32 s8, s8, s63                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_1
label_GW_B1_FD0_VW4_GSU1_Else:
label_GW_B1_FD0_VW1_GSU1_Else:
label_GW_B1_FD0_VW1_GSU1_Then:
// edge store (deferred)
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B1_FD0_VW1_Then_Deferred, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_2             // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred
label_ThenDeferredDir_2:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred
/* ============================================================ */
/*  Edge store B1 FD0 VW1 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B1_FD0_VW1_Then_Deferred_Return:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s63, label_GW_End_1, 4                   // target branch offset
s_cmp_ge_i32 s63, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_2       // jump when positive
s_abs_i32 s63, s63                                 // abs offset
s_sub_u32 s8, s8, s63                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_1
label_ThenDeferredReturnDir_2:
s_add_u32 s8, s8, s63                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End_1
label_SK_Partials_1:
label_GW_Partials_E0:
// writePartials (deferred)
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_Partials_E0_Deferred, 4    // target branch offset
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_Partials_E0_Deferred
/* ============================================================ */
/*  WritePartials block deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_Partials_E0_Deferred_Return:
s_branch label_GW_End_1                            // jump to end
label_GW_End_1:
s_mov_b32 s[sgprAlpha], s62                        // Restore alpha value
label_PersistentLoopClose:
s_cmp_ge_u32 s[sgprPersistentIteration], s[sgprPersistentIterationEnd] // Check whether assigned work is exhausted
s_cbranch_scc1 label_StaticGrid_CloseDone
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_PersistentLoopStart, 4        // target branch offset
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_PersistentLoopStart
label_StaticGrid_CloseDone:
// persistent loop done, skip deferred blocks
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_KernelEnd, 4                  // target branch offset
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_KernelEnd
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

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=17 */
s_mov_b64 s[sgprSrdWS:sgprSrdWS+1], s[sgprAddressWS:sgprAddressWS+1]
s_mov_b32 s[sgprSrdWS+2], BufferOOB
s_mov_b32 s[sgprSrdWS+3], Srd127_96

s_mul_i32 s74, 0x800, s8                           // Offset to correct partials tile (low word)
s_mul_hi_u32 s63, 0x800, s8                        // partials tile offset (high word) for 64-bit SRD
s_add_u32 s[sgprSrdWS+0], s[sgprSrdWS+0], s74      // add lo to SRD
s_addc_u32 s[sgprSrdWS+1], s[sgprSrdWS+1], s63     // add hi (offset high word + lo carry) to SRD
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 */

/******************************************/
/* Fixup Batch #0 (d1,d0,vc1,vc0) =       */
/*      (0,0,0,0:vw4); (1,0,0,0:vw4)      */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_lshlrev_b32 v19, 4, v[vgprSerial]                // v19 = v[vgprSerial] * 16
s_mov_b32 s74, 0                                   // Init sgpr offset
buffer_load_dwordx4 v[28:31], v19, s[sgprSrdWS:sgprSrdWS+3], s74 offen offset:0 sc0 sc1 // load WS
s_add_u32 s74, s74, 1024                           // Inc sgpr offset
buffer_load_dwordx4 v[32:35], v19, s[sgprSrdWS:sgprSrdWS+3], s74 offen offset:0 sc0 sc1 // load WS
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]
s_nop 1                                            // 2 wait states required before reading vgpr

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16

s_waitcnt vmcnt(1)                                 // wait C (interleaved) 1 = 2 - 0 + 0 - 1
v_add_f32 v[vgprValuC+16], v[vgprValuC+16], v28    // accum partials
v_add_f32 v[vgprValuC+17], v[vgprValuC+17], v29    // accum partials
v_add_f32 v[vgprValuC+18], v[vgprValuC+18], v30    // accum partials
v_add_f32 v[vgprValuC+19], v[vgprValuC+19], v31    // accum partials

s_waitcnt vmcnt(0)                                 // wait C (interleaved) 0 = 2 - 1 + 0 - 1
v_add_f32 v[vgprValuC+20], v[vgprValuC+20], v32    // accum partials
v_add_f32 v[vgprValuC+21], v[vgprValuC+21], v33    // accum partials
v_add_f32 v[vgprValuC+22], v[vgprValuC+22], v34    // accum partials
v_add_f32 v[vgprValuC+23], v[vgprValuC+23], v35    // accum partials
v_accvgpr_write_b32 acc0, v[vgprValuC+16]          // copy vreg[0] to acc
v_accvgpr_write_b32 acc1, v[vgprValuC+17]          // copy vreg[1] to acc
v_accvgpr_write_b32 acc2, v[vgprValuC+18]          // copy vreg[2] to acc
v_accvgpr_write_b32 acc3, v[vgprValuC+19]          // copy vreg[3] to acc
v_accvgpr_write_b32 acc4, v[vgprValuC+20]          // copy vreg[4] to acc
v_accvgpr_write_b32 acc5, v[vgprValuC+21]          // copy vreg[5] to acc
v_accvgpr_write_b32 acc6, v[vgprValuC+22]          // copy vreg[6] to acc
v_accvgpr_write_b32 acc7, v[vgprValuC+23]          // copy vreg[7] to acc
s_nop 1                                            // 2 wait states required before reading vgpr
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// return from deferred fixup block
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_Fixup_E0_Deferred_Return, 4   // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_FixupDeferredReturnDir        // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_Fixup_E0_Deferred_Return
label_FixupDeferredReturnDir:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_Fixup_E0_Deferred_Return
label_GW_B0_FD0_VW1_Then_Deferred:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=2 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v18, v5, v1, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v18, v8, v18, s[78:79]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v19, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v19, v8, v19, s[78:79]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+13], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v17, v19, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v18, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v18, v8, v18, s[78:79]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v19, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v19, v8, v19, s[78:79]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+13], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v17, v19, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v18, v5, v1, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v18, v8, v18, s[78:79]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v19, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v19, v8, v19, s[78:79]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+13], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v17, v19, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v18, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v18, v8, v18, s[78:79]               // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v19, v5, v6, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v19, v8, v19, s[78:79]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+5], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+13], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */

/* apply mask, calc new C and issue writes */
buffer_store_dword v9, v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dword v17, v19, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B0_FD0_VW1_Then_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir             // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return
label_DeferredReturnDir:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return
label_GW_B0_FD0_VW4_Then_Deferred:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=2 */
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v8, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v9, v5, v1, 2                       // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v9, v8, v9, s[78:79]                 // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v17, v5, v1, 2                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v17, v8, v17, s[78:79]               // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */

/* apply mask, calc new C and issue writes */
buffer_store_dwordx4 v[20:23], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
buffer_store_dwordx4 v[24:27], v17, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
// jump to end
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B0_FD0_VW4_Then_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_1           // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return
label_DeferredReturnDir_1:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return
label_GW_B1_FD0_VW1_Then_Deferred:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=2 */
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
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta
label_Activation_Gelu_Beta:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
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
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+15]          // k1 * x
v_fma_f32 v6, v[vgprValuC+15], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+15], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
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
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+15]          // k1 * x
v_fma_f32 v6, v[vgprValuC+15], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+15], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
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
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+15]          // k1 * x
v_fma_f32 v6, v[vgprValuC+15], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+15], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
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
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+15]          // k1 * x
v_fma_f32 v6, v[vgprValuC+15], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+15], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta
label_Activation_Relu_Beta:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_max_f32 v[vgprValuC+15], v[vgprValuC+15], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_max_f32 v[vgprValuC+15], v[vgprValuC+15], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_max_f32 v[vgprValuC+15], v[vgprValuC+15], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_max_f32 v[vgprValuC+15], v[vgprValuC+15], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta
label_Activation_Sigmoid_Beta:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v[vgprValuC+15], 0xbfb8aa3b, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+15], v[vgprValuC+15]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+15], 1.0, v[vgprValuC+15]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+15], v[vgprValuC+15]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v[vgprValuC+15], 0xbfb8aa3b, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+15], v[vgprValuC+15]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+15], 1.0, v[vgprValuC+15]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+15], v[vgprValuC+15]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v[vgprValuC+15], 0xbfb8aa3b, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+15], v[vgprValuC+15]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+15], 1.0, v[vgprValuC+15]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+15], v[vgprValuC+15]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v[vgprValuC+15], 0xbfb8aa3b, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+15], v[vgprValuC+15]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+15], 1.0, v[vgprValuC+15]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+15], v[vgprValuC+15]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta
label_Activation_Silu_Beta:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+15], v[vgprValuC+15], v6     // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+15], v[vgprValuC+15], v6     // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+15], v[vgprValuC+15], v6     // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+15], v[vgprValuC+15], v6     // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta
label_Activation_Clamp_Beta:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_min_f32 v[vgprValuC+15], s[sgpractivationBeta], v[vgprValuC+15] // min(x, beta)
v_max_f32 v[vgprValuC+15], s[sgpractivationAlpha], v[vgprValuC+15] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_min_f32 v[vgprValuC+15], s[sgpractivationBeta], v[vgprValuC+15] // min(x, beta)
v_max_f32 v[vgprValuC+15], s[sgpractivationAlpha], v[vgprValuC+15] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v1, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_min_f32 v[vgprValuC+15], s[sgpractivationBeta], v[vgprValuC+15] // min(x, beta)
v_max_f32 v[vgprValuC+15], s[sgpractivationAlpha], v[vgprValuC+15] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v23, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v20, v23, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v24, v6, s74
v_lshlrev_b32 v24, 0x2, v24                        // Bias address scaled by BPE
ds_read_b32 v21, v24 offset:0                      // load Bias
ds_read_b32 v22, v24 offset:256                    // load scaleAlpha
v_add_lshl_u32 v23, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v23, v10, v23, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v28, v3, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDC clip if OOB. offset
buffer_load_short_d16 v25, v28, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v29, v6, s74
v_lshlrev_b32 v29, 0x2, v29                        // Bias address scaled by BPE
ds_read_b32 v26, v29 offset:0                      // load Bias
ds_read_b32 v27, v29 offset:256                    // load scaleAlpha
v_add_lshl_u32 v28, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v28, v10, v28, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v22, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v20 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+7], v6, s[sgprBeta]         // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v23, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v27, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_cvt_f32_bf16 v6, v25 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+15], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_add_f32 v[vgprValuC+15], v26, v[vgprValuC+15]    // C += bias
v_min_f32 v[vgprValuC+15], s[sgpractivationBeta], v[vgprValuC+15] // min(x, beta)
v_max_f32 v[vgprValuC+15], s[sgpractivationAlpha], v[vgprValuC+15] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v28, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_Beta:
// jump to end
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B1_FD0_VW1_Then_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_2           // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred_Return
label_DeferredReturnDir_2:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B1_FD0_VW1_Then_Deferred_Return
label_GW_B1_FD0_VW4_Then_Deferred:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=2 */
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
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[28:29], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v19 offset:0                // load Bias
ds_read_b128 v[36:39], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v40, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[30:31], v40, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v41, v1, s74
v_lshlrev_b32 v41, 0x2, v41                        // Bias address scaled by BPE
v_add_lshl_u32 v40, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[36:37], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[38:39], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_1
label_Activation_Gelu_Beta_1:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[28:29], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v19 offset:0                // load Bias
ds_read_b128 v[36:39], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v40, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[30:31], v40, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v41, v1, s74
v_lshlrev_b32 v41, 0x2, v41                        // Bias address scaled by BPE
v_add_lshl_u32 v40, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[36:37], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[38:39], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // C += bias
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
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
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
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_1
label_Activation_Relu_Beta_1:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[28:29], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v19 offset:0                // load Bias
ds_read_b128 v[36:39], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v40, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[30:31], v40, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v41, v1, s74
v_lshlrev_b32 v41, 0x2, v41                        // Bias address scaled by BPE
v_add_lshl_u32 v40, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[36:37], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[38:39], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_max_f32 v[vgprValuC+16], v[vgprValuC+16], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+17], v[vgprValuC+17], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+18], v[vgprValuC+18], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+19], v[vgprValuC+19], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_max_f32 v[vgprValuC+20], v[vgprValuC+20], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+21], v[vgprValuC+21], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+22], v[vgprValuC+22], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+23], v[vgprValuC+23], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_1
label_Activation_Sigmoid_Beta_1:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[28:29], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v19 offset:0                // load Bias
ds_read_b128 v[36:39], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v40, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[30:31], v40, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v41, v1, s74
v_lshlrev_b32 v41, 0x2, v41                        // Bias address scaled by BPE
v_add_lshl_u32 v40, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[36:37], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[38:39], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // C += bias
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
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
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
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_1
label_Activation_Silu_Beta_1:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[28:29], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v19 offset:0                // load Bias
ds_read_b128 v[36:39], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v40, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[30:31], v40, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v41, v1, s74
v_lshlrev_b32 v41, 0x2, v41                        // Bias address scaled by BPE
v_add_lshl_u32 v40, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[36:37], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[38:39], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // C += bias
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
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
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
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_Beta_1
label_Activation_Clamp_Beta_1:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Beta Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v11, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[28:29], v11, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[32:35], v19 offset:0                // load Bias
ds_read_b128 v[36:39], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
v_add_lshl_u32 v40, v3, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDC clip if OOB. offset
buffer_load_dwordx2 v[30:31], v40, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0 // load C
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v41, v1, s74
v_lshlrev_b32 v41, 0x2, v41                        // Bias address scaled by BPE
v_add_lshl_u32 v40, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v40, v10, v40, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt 0                                        // wait for Beta, Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[36:37], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[38:39], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+16], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v28 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+17], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+18], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v29 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+19], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // C += bias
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
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[36:37], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(36)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[38:39], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(36)(2)
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+20], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v30 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+21], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_0             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+22], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_cvt_f32_bf16 v6, v31 src0_sel:WORD_1             // cvt bf16 to fp32. 
v_fmac_f32 v[vgprValuC+23], v6, s[sgprBeta]        // finalSum = sum*alpha + C*beta
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_min_f32 v[vgprValuC+20], s[sgpractivationBeta], v[vgprValuC+20] // min(x, beta)
v_max_f32 v[vgprValuC+20], s[sgpractivationAlpha], v[vgprValuC+20] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+21], s[sgpractivationBeta], v[vgprValuC+21] // min(x, beta)
v_max_f32 v[vgprValuC+21], s[sgpractivationAlpha], v[vgprValuC+21] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+22], s[sgpractivationBeta], v[vgprValuC+22] // min(x, beta)
v_max_f32 v[vgprValuC+22], s[sgpractivationAlpha], v[vgprValuC+22] // max(alpha, min(x, beta))
v_min_f32 v[vgprValuC+23], s[sgpractivationBeta], v[vgprValuC+23] // min(x, beta)
v_max_f32 v[vgprValuC+23], s[sgpractivationAlpha], v[vgprValuC+23] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v40, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_Beta_1:
// jump to end
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B1_FD0_VW4_Then_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_3           // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred_Return
label_DeferredReturnDir_3:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B1_FD0_VW4_Then_Deferred_Return
label_GW_B0_FD0_VW1_Then_Deferred_1:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=2 */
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
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_3
label_Activation_Gelu_3:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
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
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+15]          // k1 * x
v_fma_f32 v6, v[vgprValuC+15], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+15], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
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
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+15]          // k1 * x
v_fma_f32 v6, v[vgprValuC+15], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+15], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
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
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+15]          // k1 * x
v_fma_f32 v6, v[vgprValuC+15], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+15], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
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
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, 0x3d372713, v[vgprValuC+15]          // k1 * x
v_fma_f32 v6, v[vgprValuC+15], v6, 1.0             // 1 + (k1 * x * x)
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + k1 * x * x)
v_mul_f32 v6, 0x40135761, v6                       //  (fused 2.302208)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // e^2x + 1
v_rcp_f32 v6, v6                                   // 1 / (e^2x + 1)
s_nop 0                                            // 1 wait states
v_fma_f32 v6, -2.0, v6, 2.0                        //  ( + 1 (fused))
v_mul_f32 v6, v[vgprValuC+15], v6                  // x * (1 + tanh(...))
v_mul_f32 v[vgprValuC+15], 0.5, v6                 // 0.5 * x * (1 + tanh(...))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_3
label_Activation_Relu_3:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_max_f32 v[vgprValuC+15], v[vgprValuC+15], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_max_f32 v[vgprValuC+15], v[vgprValuC+15], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_max_f32 v[vgprValuC+15], v[vgprValuC+15], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_max_f32 v[vgprValuC+7], v[vgprValuC+7], 0        // x = max(0, x)
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_max_f32 v[vgprValuC+15], v[vgprValuC+15], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_3
label_Activation_Sigmoid_3:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v[vgprValuC+15], 0xbfb8aa3b, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+15], v[vgprValuC+15]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+15], 1.0, v[vgprValuC+15]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+15], v[vgprValuC+15]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v[vgprValuC+15], 0xbfb8aa3b, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+15], v[vgprValuC+15]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+15], 1.0, v[vgprValuC+15]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+15], v[vgprValuC+15]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v[vgprValuC+15], 0xbfb8aa3b, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+15], v[vgprValuC+15]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+15], 1.0, v[vgprValuC+15]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+15], v[vgprValuC+15]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v[vgprValuC+7], 0xbfb8aa3b, v[vgprValuC+7] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+7], v[vgprValuC+7]           // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+7], 1.0, v[vgprValuC+7]      // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+7], v[vgprValuC+7]           // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v[vgprValuC+15], 0xbfb8aa3b, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v[vgprValuC+15], v[vgprValuC+15]         // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v[vgprValuC+15], 1.0, v[vgprValuC+15]    // 1 + exp(-x)
v_rcp_f32 v[vgprValuC+15], v[vgprValuC+15]         // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_3
label_Activation_Silu_3:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+15], v[vgprValuC+15], v6     // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+15], v[vgprValuC+15], v6     // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+15], v[vgprValuC+15], v6     // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+7]  //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+7], v[vgprValuC+7], v6       // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_mul_f32 v6, -1.4426950408889634, v[vgprValuC+15] //  (fused -1.442695)
v_exp_f32 v6, v6                                   // exp step 2
s_nop 0                                            // 1 wait states
v_add_f32 v6, 1.0, v6                              // 1 + exp(-x)
v_rcp_f32 v6, v6                                   // 1 / (1 + exp(-x))
s_nop 0                                            // 1 wait states
v_mul_f32 v[vgprValuC+15], v[vgprValuC+15], v6     // x / (1 + exp(-x))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_3
label_Activation_Clamp_3:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw1); (0,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc0            // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+15], acc1           // copy acc to vreg[1]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (0, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_min_f32 v[vgprValuC+15], s[sgpractivationBeta], v[vgprValuC+15] // min(x, beta)
v_max_f32 v[vgprValuC+15], s[sgpractivationAlpha], v[vgprValuC+15] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #1 (d1,d0,vc1,vc0) = */
/*    (0,0,0,2:vw1); (0,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(0,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc2            // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+15], acc3           // copy acc to vreg[3]

/* rC *= alpha batchElements=[(0, 0, 0, 2), (0, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_min_f32 v[vgprValuC+15], s[sgpractivationBeta], v[vgprValuC+15] // min(x, beta)
v_max_f32 v[vgprValuC+15], s[sgpractivationAlpha], v[vgprValuC+15] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #2 (d1,d0,vc1,vc0) = */
/*    (1,0,0,0:vw1); (1,0,0,1:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v1, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,1) */
v_add_co_u32 v6, vcc, v1, 1                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc4            // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+15], acc5           // copy acc to vreg[5]

/* rC *= alpha batchElements=[(1, 0, 0, 0), (1, 0, 0, 1)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_min_f32 v[vgprValuC+15], s[sgpractivationBeta], v[vgprValuC+15] // min(x, beta)
v_max_f32 v[vgprValuC+15], s[sgpractivationAlpha], v[vgprValuC+15] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #3 (d1,d0,vc1,vc0) = */
/*    (1,0,0,2:vw1); (1,0,0,3:vw1)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(1,0,0,2) */
v_add_co_u32 v6, vcc, v1, 2                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v23, v6, s74
v_lshlrev_b32 v23, 0x2, v23                        // Bias address scaled by BPE
ds_read_b32 v20, v23 offset:0                      // load Bias
ds_read_b32 v21, v23 offset:256                    // load scaleAlpha
v_add_lshl_u32 v22, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v22, v10, v22, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,3) */
v_add_co_u32 v6, vcc, v1, 3                        // coord0.1: coord0 += d0*sg0*VW + vc0
v_cmp_lt_u32 s[74:75], v6, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v27, v6, s74
v_lshlrev_b32 v27, 0x2, v27                        // Bias address scaled by BPE
ds_read_b32 v24, v27 offset:0                      // load Bias
ds_read_b32 v25, v27 offset:256                    // load scaleAlpha
v_add_lshl_u32 v26, v5, v6, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v26, v10, v26, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+7], acc6            // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+15], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(1, 0, 0, 2), (1, 0, 0, 3)] */
v_mul_f32 v[vgprValuC+7], s[sgprAlpha], v[vgprValuC+7] // *= alpha
v_mul_f32 v[vgprValuC+15], s[sgprAlpha], v[vgprValuC+15] // *= alpha
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_mul_f32 v[vgprValuC+7], v21, v[vgprValuC+7]      // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+7], v20, v[vgprValuC+7]      // C += bias
v_min_f32 v[vgprValuC+7], s[sgpractivationBeta], v[vgprValuC+7] // min(x, beta)
v_max_f32 v[vgprValuC+7], s[sgpractivationAlpha], v[vgprValuC+7] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v11, v[vgprValuC+7], v[vgprValuC+7] // convert C to bf16 in gwvw==1
buffer_store_short v11, v22, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_mul_f32 v[vgprValuC+15], v25, v[vgprValuC+15]    // *= ScaleAlphaVecVMul
v_add_f32 v[vgprValuC+15], v24, v[vgprValuC+15]    // C += bias
v_min_f32 v[vgprValuC+15], s[sgpractivationBeta], v[vgprValuC+15] // min(x, beta)
v_max_f32 v[vgprValuC+15], s[sgpractivationAlpha], v[vgprValuC+15] // max(alpha, min(x, beta))
v_cvt_pk_bf16_f32 v19, v[vgprValuC+15], v[vgprValuC+15] // convert C to bf16 in gwvw==1
buffer_store_short v19, v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_3:
// jump to end
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B0_FD0_VW1_Then_Deferred_Return_1, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_4           // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return_1
label_DeferredReturnDir_4:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred_Return_1
label_GW_B0_FD0_VW4_Then_Deferred_1:

/* edge=1, allocate 6 sgpr. perBatchTmpS=4 perBatchMaskS=2 perElementMaskS=0 elementsPerBatch=2 */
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
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v37, v1, s74
v_lshlrev_b32 v37, 0x2, v37                        // Bias address scaled by BPE
v_add_lshl_u32 v36, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v36, v10, v36, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v36, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_4
label_Activation_Gelu_4:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v37, v1, s74
v_lshlrev_b32 v37, 0x2, v37                        // Bias address scaled by BPE
v_add_lshl_u32 v36, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v36, v10, v36, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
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
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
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
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v36, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_4
label_Activation_Relu_4:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v37, v1, s74
v_lshlrev_b32 v37, 0x2, v37                        // Bias address scaled by BPE
v_add_lshl_u32 v36, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v36, v10, v36, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_pk_add_f32 v[vgprValuC+16:vgprValuC+16+1], v[28:29], v[vgprValuC+16:vgprValuC+16+1] // C += bias
v_pk_add_f32 v[vgprValuC+18:vgprValuC+18+1], v[30:31], v[vgprValuC+18:vgprValuC+18+1] // C += bias
v_max_f32 v[vgprValuC+16], v[vgprValuC+16], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+17], v[vgprValuC+17], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+18], v[vgprValuC+18], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+19], v[vgprValuC+19], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v20, v[vgprValuC+16], v[vgprValuC+17] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v21, v[vgprValuC+18], v[vgprValuC+19] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], v[32:33], v[vgprValuC+20:vgprValuC+20+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], v[34:35], v[vgprValuC+22:vgprValuC+22+1] // *= ScaleAlphaVecVMulPK(32)(2)
v_pk_add_f32 v[vgprValuC+20:vgprValuC+20+1], v[28:29], v[vgprValuC+20:vgprValuC+20+1] // C += bias
v_pk_add_f32 v[vgprValuC+22:vgprValuC+22+1], v[30:31], v[vgprValuC+22:vgprValuC+22+1] // C += bias
v_max_f32 v[vgprValuC+20], v[vgprValuC+20], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+21], v[vgprValuC+21], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+22], v[vgprValuC+22], 0      // x = max(0, x)
v_max_f32 v[vgprValuC+23], v[vgprValuC+23], 0      // x = max(0, x)
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v36, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_4
label_Activation_Sigmoid_4:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v37, v1, s74
v_lshlrev_b32 v37, 0x2, v37                        // Bias address scaled by BPE
v_add_lshl_u32 v36, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v36, v10, v36, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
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
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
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
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v36, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_4
label_Activation_Silu_4:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v37, v1, s74
v_lshlrev_b32 v37, 0x2, v37                        // Bias address scaled by BPE
v_add_lshl_u32 v36, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v36, v10, v36, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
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
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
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
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v36, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_Activation_End_4
label_Activation_Clamp_4:
/* optSingleColVgpr=0 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Edge_Mask optSrdIncForRow=0 factorDim=0 */

/******************************************/
/* Global Write Edge Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_mov_b32 v10, BufferOOB
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v19, v1, s74
v_lshlrev_b32 v19, 0x2, v19                        // Bias address scaled by BPE
s_waitcnt lgkmcnt(0)                               // Wait for LDS write
s_barrier                                          // LDS write barrier
ds_read_b128 v[28:31], v19 offset:0                // load Bias
ds_read_b128 v[32:35], v19 offset:256              // load scaleAlpha
v_add_lshl_u32 v11, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v11, v10, v11, s[78:79]              // LDD clip if OOB. offset
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_co_u32 v2, vcc, v2, 16                       // coord1.1: coord1Vgpr += d1*sg1*VW + vc1

/* Fix for UseInitialStridesCD, emitAddressSetupCode */
s_mul_i32 s74, s[sgprStrideC1J], 16                // scale stride
v_add_i32 v3, v3, s74                              // ROWINC- Move cinRowPtr to next row
s_mul_i32 s74, s[sgprStrideD1J], 16                // scale stride
v_add_i32 v5, v5, s74                              // Move coutRowPtrD to next row
v_cmp_lt_u32 s[74:75], v1, s[sgprSizeI]            // coord0 < size0
v_cmp_lt_u32 s[78:79], v2, s[sgprSizeJ]            // coord1 < size1
s_and_b64 s[78:79], s[74:75], s[78:79]             // in0 && in1
s_mul_i32 s74, 16, s[sgprWorkGroup0]               // wgp0 * MT0
v_sub_u32 v37, v1, s74
v_lshlrev_b32 v37, 0x2, v37                        // Bias address scaled by BPE
v_add_lshl_u32 v36, v5, v1, 1                      // scaleToBpe: accumulate d0 lower and *= bpe into Cin addr (multiple bpe)
v_cndmask_b32 v36, v10, v36, s[78:79]              // LDD clip if OOB. offset
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+16:vgprValuC+16+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+18:vgprValuC+18+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+20:vgprValuC+20+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+20:vgprValuC+20+1] op_sel_hi:[0,1,1] // *= alpha (pk)
v_pk_mul_f32 v[vgprValuC+22:vgprValuC+22+1], s[sgprAlpha:sgprAlpha+1], v[vgprValuC+22:vgprValuC+22+1] op_sel_hi:[0,1,1] // *= alpha (pk)
s_waitcnt lgkmcnt(0)                               // wait for Bias LDS, ScaleAlphaVec

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_pk_mul_f32 v[vgprValuC+16:vgprValuC+16+1], v[32:33], v[vgprValuC+16:vgprValuC+16+1] // *= ScaleAlphaVecVMulPK(32)(0)
v_pk_mul_f32 v[vgprValuC+18:vgprValuC+18+1], v[34:35], v[vgprValuC+18:vgprValuC+18+1] // *= ScaleAlphaVecVMulPK(32)(2)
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
buffer_store_dwordx2 v[20:21], v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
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
v_cvt_pk_bf16_f32 v24, v[vgprValuC+20], v[vgprValuC+21] // convert C to bf16 and Pack with neighbor
v_cvt_pk_bf16_f32 v25, v[vgprValuC+22], v[vgprValuC+23] // convert C to bf16 and Pack with neighbor
buffer_store_dwordx2 v[24:25], v36, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
label_Activation_End_4:
// jump to end
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B0_FD0_VW4_Then_Deferred_Return_1, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_DeferredReturnDir_5           // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_1
label_DeferredReturnDir_5:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred_Return_1
label_GW_Partials_E0_Deferred:
.set vgprValuC, 0
s_mov_b64 s[sgprSrdWS:sgprSrdWS+1], s[sgprAddressWS:sgprAddressWS+1]
s_mov_b32 s[sgprSrdWS+2], BufferOOB
s_mov_b32 s[sgprSrdWS+3], Srd127_96

s_mul_i32 s8, 0x800, s[sgprPersistentWorkGroupIndex] // Offset to correct partials tile (low word)
s_mul_hi_u32 s9, 0x800, s[sgprPersistentWorkGroupIndex] // partials tile offset (high word) for 64-bit SRD
s_add_u32 s[sgprSrdWS+0], s[sgprSrdWS+0], s8       // add lo to SRD
s_addc_u32 s[sgprSrdWS+1], s[sgprSrdWS+1], s9      // add hi (offset high word + lo carry) to SRD

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=2 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 */

/******************************************/
/* Partials Write Batch #0 (d1,d0,vc1,vc0) = */
/*      (0,0,0,0:vw4); (1,0,0,0:vw4)      */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
v_accvgpr_read_b32 v[vgprValuC+20], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+21], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+22], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+23], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+24], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+25], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+26], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+27], acc7           // copy acc to vreg[7]
s_nop 1                                            // 2 wait states required before reading vgpr

/* apply mask, calc new C and issue writes */
v_mov_b32 v13, 0xffff0000                          // mask for pack two bfloat16 element to 32bit
v_mov_b32 v14, 0x7fff0000                          // fp32 Nan
v_mov_b32 v15, 0x7fff                              // rounding bias for bfloat16
v_lshlrev_b32 v11, 4, v[vgprSerial]                // v11 = v[vgprSerial] * 16
s_mov_b32 s74, 0                                   // Init sgpr offset
buffer_store_dwordx4 v[20:23], v11, s[sgprSrdWS:sgprSrdWS+3], s74 offen offset:0 sc0 sc1 // addStore
s_add_u32 s74, s74, 1024                           // Inc sgpr offset
buffer_store_dwordx4 v[24:27], v11, s[sgprSrdWS:sgprSrdWS+3], s74 offen offset:0 sc0 sc1 // addStore
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_waitcnt vmcnt(0)                                 // release: wait for partials stores before flag
s_barrier                                          // store all data before setting flag
s_lshl_b32 s74, s[sgprPersistentWorkGroupIndex], 2 // flag offset based on physical partial slot
v_readfirstlane_b32 s8, v[vgprSerial]              // Wave 0 updates flags
s_cmp_eq_u32 s8, 0                                 // Check for wave 0
s_cbranch_scc0 label_SK_SkipFlagSet                // Skip flag set
s_mov_b32 s8, 1                                    // flag data
v_mov_b32 v20, s8                                  // move flag value to vgpr
v_mov_b32 v21, 0                                   // zero vaddr offset
s_mov_b64 s[92:93], s[sgprAddressFlags:sgprAddressFlags+1]
s_mov_b32 s94, BufferOOB
s_mov_b32 s95, Srd127_96
s_sub_u32 s78, 0, exec_lo
s_subb_u32 s79, 0, exec_hi
s_and_saveexec_b64 s[78:79], s[78:79]
buffer_store_dword v20, v21, s[92:95], s74 offen offset:0 sc0 sc1 // set flag
s_waitcnt vmcnt(0)                                 // release: wait for partials stores before flag
s_mov_b64 exec, s[78:79]
label_SK_SkipFlagSet:
// jump to end
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_Partials_E0_Deferred_Return, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_PartialsDeferredReturnDir     // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_Partials_E0_Deferred_Return
label_PartialsDeferredReturnDir:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_Partials_E0_Deferred_Return
.set vgprValuC, 4
label_GW_B0_Deferred:
.set sgprAddressScaleA, UNDEF
.set sgprAddressScaleB, UNDEF
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprSrdScaleAlphaVec, UNDEF
label_GW_B0_MB:
label_GW_B0_FD0_MB:

/* Edge/NonEdge store path check (M): Size % 16 > 0 -> Edge store; else -> NonEdge store */
s_and_b32 s74, 15, s[sgprSizeI]                    // s74 = s[sgprSizeI] % 16
s_add_u32 s75, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s75                // wg0 >= nwg0-1 ?
s_cselect_b32 s74, s74, 0                          // set rem
s_cmpk_gt_u32 s74, 0                               // rem > 0
s_cbranch_scc1 label_GW_B0_FD0_VW4_MB_Else         // jump if edges required

/* Edge/NonEdge store path check (N (isSize1)): Size % 32 > 0 -> Edge store; else -> NonEdge store */
s_and_b32 s74, 31, s[sgprSizeJ]                    // s74 = s[sgprSizeJ] % 32
s_add_u32 s75, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s75                // wg1 >= nwg1-1
s_cselect_b32 s74, s74, 0                          // set rem
s_cmpk_gt_u32 s74, 0                               // rem > 0
s_cbranch_scc1 label_GW_B0_FD0_VW4_MB_Then         // jump if edges required
label_GW_B0_FD0_VW4_MB_NonEdge:

/* edge=0, allocate 4 sgpr. perBatchTmpS=4 perBatchMaskS=0 perElementMaskS=0 elementsPerBatch=2 */
/* optSingleColVgpr=1 optSharedColVgpr=0 optSGPRUsage=BufferLoad_Mask optSrdIncForRow=1 factorDim=0 */

/******************************************/
/* Global Write Batch #0 (d1,d0,vc1,vc0) = */
/*    (0,0,0,0:vw4); (1,0,0,0:vw4)        */
/******************************************/

/* calc coords, apply mask, and issue loads (if necessary) */
/* (d1,vc1,d0,vc0)=(0,0,0,0) */
/* (d1,vc1,d0,vc0)=(1,0,0,0) */
v_add_lshl_u32 v9, v5, v1, 2                       // optSingleColVgpr scaleToBpe: sharedAddrVgpr <- cinRowPtr + coord0, scaled by BPE. BSHERE:coord0=1, coord0Vgpr=1 (multiple bpe)
v_accvgpr_read_b32 v[vgprValuC+16], acc0           // copy acc to vreg[0]
v_accvgpr_read_b32 v[vgprValuC+17], acc1           // copy acc to vreg[1]
v_accvgpr_read_b32 v[vgprValuC+18], acc2           // copy acc to vreg[2]
v_accvgpr_read_b32 v[vgprValuC+19], acc3           // copy acc to vreg[3]
v_accvgpr_read_b32 v[vgprValuC+20], acc4           // copy acc to vreg[4]
v_accvgpr_read_b32 v[vgprValuC+21], acc5           // copy acc to vreg[5]
v_accvgpr_read_b32 v[vgprValuC+22], acc6           // copy acc to vreg[6]
v_accvgpr_read_b32 v[vgprValuC+23], acc7           // copy acc to vreg[7]

/* rC *= alpha batchElements=[(0, 0, 0, 0), (1, 0, 0, 0)] */

/* apply mask, calc new C and issue writes */
buffer_store_dwordx4 v[20:23], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_mul_i32 s74, s[sgprStrideD1J], 64                // scale StrideD *= numRows(16) * bpe
s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s74        // incToNextRow(16): gra SRD += inc(lower)
s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0         // incToNextRow(16): gra SRD += inc(upper)
buffer_store_dwordx4 v[24:27], v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0 nt // store D
s_waitcnt lgkmcnt(0)                               // drain bias/SAV LDS reads
s_barrier                                          // sync waves before subtile paired stores
s_nop 0                                            // 1 wait state required when next inst writes vgprs held by previous dwordx4 store inst
s_branch label_GW_End                              // jump to end
label_GW_B0_FD0_VW4_MB_NonEdgeEnd:
label_GW_B0_FD0_VW4_MB_Then:
// edge store (deferred)
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B0_FD0_VW4_Then_Deferred, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir_1             // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred
label_ThenDeferredDir_1:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW4_Then_Deferred
/* ============================================================ */
/*  Edge store B0 FD0 VW4 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW4_Then_Deferred_Return:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s62, label_GW_End, 4                     // target branch offset
s_cmp_ge_i32 s62, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir_1       // jump when positive
s_abs_i32 s62, s62                                 // abs offset
s_sub_u32 s8, s8, s62                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End
label_ThenDeferredReturnDir_1:
s_add_u32 s8, s8, s62                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End
label_GW_B0_FD0_VW4_MB_Else:
label_GW_B0_FD0_VW1_MB_Else:
label_GW_B0_FD0_VW1_MB_Then:
// edge store (deferred)
s_getpc_b64 s[74:75]                               // addr of next instr
s_add_i32 s76, label_GW_B0_FD0_VW1_Then_Deferred, 4 // target branch offset
s_cmp_ge_i32 s76, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredDir               // jump when positive
s_abs_i32 s76, s76                                 // abs offset
s_sub_u32 s74, s74, s76                            // sub target branch offset
s_subb_u32 s75, s75, 0                             // sub high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred
label_ThenDeferredDir:
s_add_u32 s74, s74, s76                            // add target branch offset
s_addc_u32 s75, s75, 0                             // add high and carry
s_setpc_b64 s[74:75]                               // branch to label_GW_B0_FD0_VW1_Then_Deferred
/* ============================================================ */
/*  Edge store B0 FD0 VW1 deferred to after persistent loop */
/*  (would have been inline here in non-deferred version) */
/* ============================================================ */
label_GW_B0_FD0_VW1_Then_Deferred_Return:
// jump to end
s_getpc_b64 s[8:9]                                 // addr of next instr
s_add_i32 s62, label_GW_End, 4                     // target branch offset
s_cmp_ge_i32 s62, 0                                // check positive or negative
s_cbranch_scc1 label_ThenDeferredReturnDir         // jump when positive
s_abs_i32 s62, s62                                 // abs offset
s_sub_u32 s8, s8, s62                              // sub target branch offset
s_subb_u32 s9, s9, 0                               // sub high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End
label_ThenDeferredReturnDir:
s_add_u32 s8, s8, s62                              // add target branch offset
s_addc_u32 s9, s9, 0                               // add high and carry
s_setpc_b64 s[8:9]                                 // branch to label_GW_End
label_GW_End:
label_KernelEnd:
s_endpgm                                           // Kernel End
label_ASM_End:  /// The end of the kernel
