## coco_caption (1 prompts)
  T1 base  verify R2 0.941 MAE 0.48 ms | draft R2 0.9991 MAE 0.055 ms | verify w {"one": 24.1018, "size": 0.1906, "ctx_k": 0.9901} ms
  T1 ntok  verify R2 0.942 MAE 0.49 ms | draft R2 0.9991 MAE 0.055 ms | verify w {"one": 23.9055, "size": 0.1902, "ctx_k": 1.0042, "ntok": 0.0479} ms
  T1 ext   verify R2 0.942 MAE 0.49 ms | draft R2 0.9991 MAE 0.054 ms | verify w {"one": 23.9529, "size": 0.1968, "ctx_k": 0.9735, "ntok": 0.0418, "leaves": -0.0088} ms
  T1 ext2  verify R2 0.943 MAE 0.49 ms | draft R2 0.9991 MAE 0.054 ms | verify w {"one": 24.467, "size": 0.1947, "ctx_k": 0.9442, "ntok": -0.0846, "leaves": -0.0322, "leaves_x_ntok": 0.0077} ms
  T0 base  verify R2 0.943 MAE 0.46 ms | draft R2 0.9991 MAE 0.052 ms | verify w {"one": 21.8361, "size": 0.1851, "ctx_k": 1.8268} ms
  T0 ntok  verify R2 0.945 MAE 0.46 ms | draft R2 0.9991 MAE 0.052 ms | verify w {"one": 21.4177, "size": 0.1847, "ctx_k": 1.8608, "ntok": 0.0836} ms
  T0 ext   verify R2 0.945 MAE 0.46 ms | draft R2 0.9992 MAE 0.048 ms | verify w {"one": 21.3709, "size": 0.1787, "ctx_k": 1.8822, "ntok": 0.0939, "leaves": 0.0077} ms
  T0 ext2  verify R2 0.945 MAE 0.45 ms | draft R2 0.9992 MAE 0.048 ms | verify w {"one": 21.4456, "size": 0.1777, "ctx_k": 1.9164, "ntok": 0.0539, "leaves": 0.0013, "leaves_x_ntok": 0.0022} ms
  T1 - T0 median verify ms by total_token-1: 9: +0.31, 19: +0.29, 29: +0.27, 39: -0.03, 49: +0.20, 59: +0.36
  T1_default_3x30: {"cycles": 94, "verify_ms_mean": 31.788, "draft_ms_mean": 7.062, "accepted_mean": 2.734, "leaves_mean": 15.372}
  T0_default_3x30: {"cycles": 68, "verify_ms_mean": 31.277, "draft_ms_mean": 7.044, "accepted_mean": 3.221, "leaves_mean": 15.632}
  11-23 T=0 model on GPU-4 T=0 cycles: {'verify_mean_error_pct': 0.3172272216034999, 'draft_mean_error_pct': -1.3332654944817057}
## sqa (1 prompts)
  T1 base  verify R2 0.931 MAE 0.33 ms | draft R2 0.9955 MAE 0.094 ms | verify w {"one": 25.0964, "size": 0.1457, "ctx_k": 0.4818} ms
  T1 ntok  verify R2 0.931 MAE 0.33 ms | draft R2 0.9955 MAE 0.094 ms | verify w {"one": 25.0578, "size": 0.1463, "ctx_k": 0.5351, "ntok": -0.0189} ms
  T1 ext   verify R2 0.931 MAE 0.35 ms | draft R2 0.9911 MAE 0.141 ms | verify w {"one": 25.1942, "size": 0.1652, "ctx_k": 0.4572, "ntok": -0.0334, "leaves": -0.0304} ms
  T1 ext2  verify R2 0.931 MAE 0.35 ms | draft R2 0.9911 MAE 0.141 ms | verify w {"one": 25.2996, "size": 0.1652, "ctx_k": 0.4453, "ntok": -0.0599, "leaves": -0.0356, "leaves_x_ntok": 0.0016} ms
  T0 base  verify R2 0.971 MAE 0.15 ms | draft R2 0.9995 MAE 0.036 ms | verify w {"one": 22.8551, "size": 0.1177, "ctx_k": 1.9497} ms
  T0 ntok  verify R2 0.971 MAE 0.15 ms | draft R2 0.9995 MAE 0.036 ms | verify w {"one": 22.9025, "size": 0.1175, "ctx_k": 1.8879, "ntok": 0.0119} ms
  T0 ext   verify R2 0.975 MAE 0.14 ms | draft R2 0.9996 MAE 0.036 ms | verify w {"one": 21.8969, "size": 0.1146, "ctx_k": 2.4239, "ntok": 0.0083, "leaves": 0.0168} ms
  T0 ext2  verify R2 0.960 MAE 0.22 ms | draft R2 0.9996 MAE 0.036 ms | verify w {"one": 21.7374, "size": 0.0997, "ctx_k": 2.5835, "ntok": 0.0365, "leaves": 0.0442, "leaves_x_ntok": -0.0019} ms
  T1 - T0 median verify ms by total_token-1: 9: +0.39, 19: +0.59, 29: +0.54, 39: +0.99, 49: +1.33, 59: +0.54
  T1_default_3x30: {"cycles": 99, "verify_ms_mean": 30.041, "draft_ms_mean": 7.41, "accepted_mean": 2.374, "leaves_mean": 16.121}
  T0_default_3x30: {"cycles": 37, "verify_ms_mean": 29.165, "draft_ms_mean": 7.194, "accepted_mean": 3.27, "leaves_mean": 16.216}
  11-23 T=0 model on GPU-4 T=0 cycles: {'verify_mean_error_pct': -0.13065834279226696, 'draft_mean_error_pct': -3.425365756206644}
## textvqa (1 prompts)
  T1 base  verify R2 0.949 MAE 0.51 ms | draft R2 0.9995 MAE 0.042 ms | verify w {"one": 21.0191, "size": 0.2104, "ctx_k": 2.2138} ms
  T1 ntok  verify R2 0.949 MAE 0.52 ms | draft R2 0.9995 MAE 0.042 ms | verify w {"one": 20.7895, "size": 0.2105, "ctx_k": 2.2574, "ntok": 0.0422} ms
  T1 ext   verify R2 0.949 MAE 0.52 ms | draft R2 0.9995 MAE 0.042 ms | verify w {"one": 20.7906, "size": 0.2107, "ctx_k": 2.2568, "ntok": 0.0421, "leaves": -0.0003} ms
  T1 ext2  verify R2 0.949 MAE 0.51 ms | draft R2 0.9995 MAE 0.042 ms | verify w {"one": 21.0757, "size": 0.2109, "ctx_k": 2.2524, "ntok": -0.0661, "leaves": -0.0149, "leaves_x_ntok": 0.0055} ms
  T0 base  verify R2 0.991 MAE 0.14 ms | draft R2 0.9993 MAE 0.041 ms | verify w {"one": 21.9379, "size": 0.1707, "ctx_k": 2.023} ms
  T0 ntok  verify R2 0.991 MAE 0.14 ms | draft R2 0.9993 MAE 0.041 ms | verify w {"one": 21.9292, "size": 0.1707, "ctx_k": 2.0342, "ntok": -0.0061} ms
  T0 ext   verify R2 0.991 MAE 0.14 ms | draft R2 0.9993 MAE 0.041 ms | verify w {"one": 21.9297, "size": 0.1717, "ctx_k": 2.0327, "ntok": -0.0068, "leaves": -0.0013} ms
  T0 ext2  verify R2 0.991 MAE 0.14 ms | draft R2 0.9993 MAE 0.041 ms | verify w {"one": 21.8934, "size": 0.1719, "ctx_k": 2.0278, "ntok": 0.0065, "leaves": 0.0014, "leaves_x_ntok": -0.0008} ms
  T1 - T0 median verify ms by total_token-1: 9: +0.31, 19: +0.43, 29: +0.47, 39: +1.15, 49: +0.93, 59: +1.66
  T1_default_3x30: {"cycles": 166, "verify_ms_mean": 32.853, "draft_ms_mean": 7.249, "accepted_mean": 2.09, "leaves_mean": 15.867}
  T0_default_3x30: {"cycles": 110, "verify_ms_mean": 32.282, "draft_ms_mean": 7.258, "accepted_mean": 3.0, "leaves_mean": 15.973}
  11-23 T=0 model on GPU-4 T=0 cycles: {'verify_mean_error_pct': -0.37188251321486065, 'draft_mean_error_pct': -3.3446355860860644}
## docvqa (1 prompts)
  T1 base  verify R2 0.952 MAE 0.46 ms | draft R2 0.9996 MAE 0.037 ms | verify w {"one": 22.4204, "size": 0.2137, "ctx_k": 1.698} ms
  T1 ntok  verify R2 0.952 MAE 0.46 ms | draft R2 0.9996 MAE 0.037 ms | verify w {"one": 22.4197, "size": 0.213, "ctx_k": 1.6576, "ntok": 0.0435} ms
  T1 ext   verify R2 0.952 MAE 0.45 ms | draft R2 0.9996 MAE 0.037 ms | verify w {"one": 22.4422, "size": 0.2076, "ctx_k": 1.6567, "ntok": 0.0449, "leaves": 0.0078} ms
  T1 ext2  verify R2 0.953 MAE 0.44 ms | draft R2 0.9996 MAE 0.037 ms | verify w {"one": 22.573, "size": 0.2081, "ctx_k": 1.7032, "ntok": -0.0459, "leaves": -0.0084, "leaves_x_ntok": 0.0053} ms
  T0 base  verify R2 0.953 MAE 0.40 ms | draft R2 0.9995 MAE 0.038 ms | verify w {"one": 23.1785, "size": 0.2007, "ctx_k": 1.3461} ms
  T0 ntok  verify R2 0.954 MAE 0.39 ms | draft R2 0.9995 MAE 0.038 ms | verify w {"one": 22.6901, "size": 0.2017, "ctx_k": 1.6068, "ntok": -0.0604} ms
  T0 ext   verify R2 0.954 MAE 0.39 ms | draft R2 0.9996 MAE 0.036 ms | verify w {"one": 22.9793, "size": 0.1905, "ctx_k": 1.5035, "ntok": -0.0551, "leaves": 0.0176} ms
  T0 ext2  verify R2 0.960 MAE 0.37 ms | draft R2 0.9996 MAE 0.036 ms | verify w {"one": 23.9374, "size": 0.1875, "ctx_k": 1.358, "ntok": -0.2438, "leaves": -0.0117, "leaves_x_ntok": 0.0115} ms
  T1 - T0 median verify ms by total_token-1: 9: +0.29, 19: +0.69, 29: +0.67, 39: +0.52, 49: +0.27, 59: +1.57
  T1_default_3x30: {"cycles": 120, "verify_ms_mean": 33.051, "draft_ms_mean": 7.254, "accepted_mean": 2.183, "leaves_mean": 15.583}
  T0_default_3x30: {"cycles": 49, "verify_ms_mean": 32.366, "draft_ms_mean": 7.333, "accepted_mean": 3.02, "leaves_mean": 15.796}
  11-23 T=0 model on GPU-4 T=0 cycles: {'verify_mean_error_pct': -0.6036399220381239, 'draft_mean_error_pct': -2.2771299623980945}
