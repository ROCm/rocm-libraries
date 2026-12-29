// Kernel ids refused by conv_cold_refusal (ConvColdRefusal.hpp), one quoted id per line
// followed by a comma. Written from measurements: a kernel is listed when its median cold/warm
// time ratio exceeds 1.25 on at least two swept NHWC 3x3 stride-1 forward/dgrad rows. Every
// id is a bf16 kernel (an fp16 twin is listed only once measured), of the checked-in packs
// (ig, label, nchw_flex, nhwc_flex) or of the engines' catalog shards the build generates
// (gfx950_conv_{fwd,dgrad}_aot_bf16_*.kdp.json).
"38b1b724-77fa-5908-83db-c8e3ad89f712",
"adb468ec-0429-5b54-b88d-d001da52e6db",
