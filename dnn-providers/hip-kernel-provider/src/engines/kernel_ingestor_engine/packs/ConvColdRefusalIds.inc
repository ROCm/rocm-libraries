// Kernel ids refused by conv_cold_refusal (ConvColdRefusal.hpp), one quoted id per line
// followed by a comma. Written from measurements: a kernel is listed when its median cold/warm
// time ratio exceeds 1.25 on at least two swept NHWC 3x3 stride-1 forward/dgrad rows. Every
// id is a bf16 kernel (an fp16 twin is listed only once measured), of the checked-in packs
// (ig, label, nchw_flex, nhwc_flex) or of the engines' catalog shards the build generates
// (gfx950_conv_{fwd,dgrad}_aot_bf16_*.kdp.json).
"11fbb03d-01f0-59a5-b0f7-d93d530330fc",
"14390bf5-7555-55ef-b6e6-df7d72c62170",
"16038978-6599-52b2-8223-fe6ca96f70c2",
"170b2a22-c596-5ee0-af16-1194a78a1982",
"191672bb-36db-5cf0-a1bb-527249e6fa78",
"20213e82-0528-58dc-b98e-b8d6dab47c4a",
"22061139-977f-5033-9f1a-e842a61248dd",
"26b170c5-8c7e-551a-b6fe-25613861cb9c",
"32eb0458-650a-5459-9b60-cf391413da58",
"38b1b724-77fa-5908-83db-c8e3ad89f712",
"491befe4-6cc4-5055-9196-b923c8625b6f",
"62c8e216-f815-5a72-97bb-55036a46b138",
"6fd1484c-6d5f-5212-91ff-abbbcbf10414",
"71416c7d-82ce-548b-a4c4-75752d37988d",
"811ff897-7add-5030-b5d7-c81c8fabf9ef",
"85385eff-1100-5b9b-a66d-a4612b14cc43",
"859a4461-31a3-54ef-bf01-c102870b6c64",
"9149c526-dd48-5615-a454-ae0ec99b1efb",
"a2a1b0e1-5b21-55cb-a985-deb9b001c402",
"a59721b6-8392-5223-8837-54dae94b00a3",
"acda2ecc-d433-5bae-b8d4-f15d000df5a3",
"adb468ec-0429-5b54-b88d-d001da52e6db",
"be05f40e-adac-50d0-bac2-9fa77b42004d",
"c019ac81-a44c-5093-99d0-d2a03cc34d2e",
"c3e48246-f504-559e-bd5a-ab6c5f16e82e",
"da574633-a3ea-5218-8485-4b36cc673711",
"dd37dcc7-7829-5be6-bb17-326ec0e6ec32",
"e6bde925-44aa-5771-87cd-8f9d46ce1130",
