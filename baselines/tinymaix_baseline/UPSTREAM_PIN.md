# Upstream Pin

- Repo: https://github.com/sipeed/TinyMaix
- Commit: 0532eceb92097dc97fb39b1d01a41f6736eb51bb
- Commit date: 2025-02-05 09:57:29 +0800
- Subject: Merge pull request #86 from jonnor/actions-fixup (master at pin time)
- Vendored on: 2026-10-17
- Vendored paths: upstream/src, upstream/include, upstream/tools/*.py, upstream/examples/mnist_arduino, upstream/LICENSE, upstream/README.md, upstream/benchmark.md
- Not vendored: doc/, tools/h5, tools/tflite, tools/tmdl, tools/quant_img*, examples/ (except mnist_arduino)

## SHA-256 of vendored files

| file | sha256 |
| --- | --- |
| tinymaix_baseline/upstream/benchmark.md | 628150c9767d7fd29f16c6360fc7a67ff680c2dd3289d02d8cd19725467e9d66 |
| tinymaix_baseline/upstream/examples/mnist_arduino/arduin_tinymaix.png | f14f59bcc28f38c7553f73a8d1cd040ea97991f6bbe36788f0302220a426654f |
| tinymaix_baseline/upstream/examples/mnist_arduino/readme.md | 98b51118747dc913d89768b8959fc5218edaade214447e8aa06d40a0e25482ba |
| tinymaix_baseline/upstream/examples/mnist_arduino/tinymaix.h | 3ed430e1dcabc647e8c058ad17a9cd95fa92c5cbd9a5613e8ceec20301a9713b |
| tinymaix_baseline/upstream/examples/mnist_arduino/tinymaix.ino | 2805baf3b8cce1e9f14ab845335afc3200f28668ef1580e254164b9b80d5f5ae |
| tinymaix_baseline/upstream/examples/mnist_arduino/tm_layers.cpp | dd68c24dfc96db202d8537fdb46d0d6a8d348c37a58671e7afa49980a3a80954 |
| tinymaix_baseline/upstream/examples/mnist_arduino/tm_model.cpp | 321c752867bbd68900acc3f28d9cb4d5b15244a3fa13b8c4398b4d394427ebb0 |
| tinymaix_baseline/upstream/examples/mnist_arduino/tm_port.h | 57e1337a12e8afd57524a4701ca4454bec2ad7f6d424f9c1bd61d209a571ffc4 |
| tinymaix_baseline/upstream/examples/mnist_arduino/tm_stat.cpp | e17e8a467cf12c49fb4a6fac65055e4404d258d3e76920d7936d63738f5f06be |
| tinymaix_baseline/upstream/include/tinymaix.h | 2b22081d7316fbea3b5f9624e4fbdaae731ea1396ca32af9fc73b4f5da84fa1d |
| tinymaix_baseline/upstream/include/tm_port.h | 198d6bc4d5749b8fc56e58bfe87eb07dd737bccada5b636a89eed9c21b32e92a |
| tinymaix_baseline/upstream/LICENSE | 1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6 |
| tinymaix_baseline/upstream/README.md | 8ed1f67b54e20f19ce4b97b4770112e156ea35d3c7b0293fb784a69a064802d6 |
| tinymaix_baseline/upstream/src/arch_arm_mvei.h | b8e561343dbf3d87a6005f8997c3cd470ff0769bdf27393df12478c7f825a046 |
| tinymaix_baseline/upstream/src/arch_arm_neon.h | e94dc60db0c621eeda5fd1bb50e2dce1eadacda2cf077068c4c85ec85738be0a |
| tinymaix_baseline/upstream/src/arch_arm_simd.h | 3fcdaa8731861fbc3ee6264a647800b5cb7ba1fab4f7b879ada05c01e4f77355 |
| tinymaix_baseline/upstream/src/arch_cpu.h | 168adc56178d2aacaa60ad9b14e43d8f12f690dfbc9ed61de476718804d4c3b6 |
| tinymaix_baseline/upstream/src/arch_cskyv2.h | 7c0f9bae0bbd7a4ef1ee84135171fe6b661e0147cd5a9ae30ce4127c24db0b05 |
| tinymaix_baseline/upstream/src/arch_rv32p.h | 0859fec4f3582fdcbdfed0d1f3e22805d13906076329885b08db7fc2edc71dea |
| tinymaix_baseline/upstream/src/arch_rv64v.h | 3e93c7d7e6dbe0da898be4ae605d6125f5ae388f7f280c71109a0e64e35cbe36 |
| tinymaix_baseline/upstream/src/arch_x86_sse2.h | 66eb42807dfc38cc82fc8a8a8e7c8bd5dc661fc6c6d9838822aec20f06357107 |
| tinymaix_baseline/upstream/src/tm_layers_fp8.c | dd4ef8ab17273e13ad7aac3a134e40b2e82ea6e42c91467c6f581c2cbe6b7994 |
| tinymaix_baseline/upstream/src/tm_layers_O1.c | 05ce90112c0b35efd69fe494b41b9042e9fcd9a6d0f88fa115c20c72b7d1ed1c |
| tinymaix_baseline/upstream/src/tm_layers.c | d3c88b4e0ac43cb4a79f0b07b6ae3df0c63b62945067164ca132d1d0e83d66d7 |
| tinymaix_baseline/upstream/src/tm_model.c | e0fe8897d0df800b47edaedcc384e45d8b547fd1b0fcf7500ca2f29f2f363294 |
| tinymaix_baseline/upstream/src/tm_stat.c | 89e0bd02e0f40abce217fcf47ea0af8733b46ea046be6ec0aeff675182d103cd |
| tinymaix_baseline/upstream/tools/h5_to_tflite.py | ee68c7e43dd302e2c962517ca5a7d5e85fcaf805d68b6d2a743e662fc9e28d2e |
| tinymaix_baseline/upstream/tools/img2c.py | 8c9eadb757269c0b82f4166717b9cc6f4300f44bc0f5ca27b88f1cb4ed98eeba |
| tinymaix_baseline/upstream/tools/resize_img.py | 3eb07369df7800d666ba858dd8a6720149f7b283fa7f6593a1c53bca0d674639 |
| tinymaix_baseline/upstream/tools/tflite_reader.py | 2b2a893c5c1dbfad245fbee04dc693fd29160fabe86a934916905820e11f602b |
| tinymaix_baseline/upstream/tools/tflite2tmdl.py | 4ea098904b90a0915e997445466a4b0783c079584a5245fc9de8d64b2ef63abb |
| tinymaix_baseline/upstream/tools/tmdl2header.py | 479570e782d4d2d3d5ff9b429112714009a2afe997aabbcfaa0b1d827cc14f37 |

