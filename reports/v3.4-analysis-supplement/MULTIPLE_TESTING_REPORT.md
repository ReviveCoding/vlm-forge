# Multiple Testing Report

VLM-Forge 3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL. V34-CP05 failed its frozen cross-state replication gate. This Advanced Analysis Supplement is post-hoc diagnostic work and does not revise, reopen, or re-authorize V3.4.

CORE families use Holm; exploratory families use BH-FDR. Raw p, adjusted p, effect, and N are preserved in the ledger.

| family | test | effect | n | raw_p | adjusted_p | method | evidence_class |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CORE | state_pair_eta_spearman\|development\|S1-S2\|0.005 | 0.4126139353823617 | 192 | 2.7290991591522726e-09 | 6.004018150135e-08 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|development\|S1-S3\|0.005 | 0.2887244662669886 | 192 | 4.878066074055816e-05 | 0.0007317099111083 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|development\|S2-S3\|0.005 | 0.3286815370425631 | 192 | 3.2464151971747e-06 | 5.518905835196989e-05 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|development\|S1-S2\|0.01 | 0.6121178417383285 | 192 | 3.986901541941186e-21 | 1.634629632195886e-19 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|development\|S1-S3\|0.01 | 0.4371744703361094 | 192 | 2.2969336187033856e-10 | 5.7423340467584645e-09 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|development\|S2-S3\|0.01 | 0.4194500583240649 | 192 | 1.397855707851971e-09 | 3.2150681280595336e-08 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|development\|S1-S2\|0.02 | 0.5406132165043541 | 192 | 5.776166143316675e-16 | 1.9061348272945028e-14 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|development\|S1-S3\|0.02 | 0.4913480319019071 | 192 | 4.610381550086855e-13 | 1.3831144650260566e-11 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|development\|S2-S3\|0.02 | 0.4778504191194423 | 192 | 2.4031284809665588e-12 | 6.969072594803019e-11 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|development\|S1-S2\|0.04 | 0.4993353769362233 | 192 | 1.676393820462194e-13 | 5.364460225479021e-12 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|development\|S1-S3\|0.04 | 0.5713062555950411 | 192 | 5.0041596872521115e-18 | 1.8014974874107599e-16 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|development\|S2-S3\|0.04 | 0.4973957626888751 | 192 | 2.148425587743373e-13 | 6.660119322004455e-12 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S1-S2\|0.005 | 0.2282967032967032 | 64 | 0.0696130316713446 | 0.208839095014034 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S1-S3\|0.005 | 0.0706043956043956 | 64 | 0.5793083129688772 | 0.5793083129688772 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S2-S3\|0.005 | 0.158562271062271 | 64 | 0.2107770418191744 | 0.4215540836383489 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S1-S2\|0.01 | 0.2566391941391941 | 64 | 0.0406509903090596 | 0.1626039612362387 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S1-S3\|0.01 | 0.3148351648351648 | 64 | 0.0112822186658082 | 0.1015399679922746 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S2-S3\|0.01 | 0.3246794871794871 | 64 | 0.0088557997009925 | 0.0885579970099255 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S1-S2\|0.02 | 0.2913461538461538 | 64 | 0.0195041852408223 | 0.156033481926579 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S1-S3\|0.02 | 0.3498168498168497 | 64 | 0.0046041631098283 | 0.0506457942081123 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S2-S3\|0.02 | 0.4087912087912087 | 64 | 0.0007973956548165 | 0.0111635391674312 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S1-S2\|0.04 | 0.2883699633699633 | 64 | 0.0208429473266267 | 0.156033481926579 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S1-S3\|0.04 | 0.3755494505494505 | 64 | 0.0022285051944808 | 0.0267420623337704 | Holm | POSTHOC_DERIVED |
| CORE | state_pair_eta_spearman\|sealed_replication\|S2-S3\|0.04 | 0.2805860805860806 | 64 | 0.0247187764061949 | 0.156033481926579 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|student_entropy\|curve_utility_mae | 0.6468604475924951 | 576 | 1.4175878567388913e-69 | 8.647285926107238e-68 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|student_entropy\|ssi_mean_range | 0.6156505541920337 | 576 | 2.2074148264670802e-61 | 1.2582264510862358e-59 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|student_entropy\|edit_similarity | -0.4968790312863699 | 576 | 3.0362819332361303e-37 | 1.6699550632798717e-35 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|teacher_entropy\|curve_utility_mae | 0.4750357300593369 | 576 | 9.259441298867325e-34 | 4.9075038883996815e-32 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|teacher_entropy\|ssi_mean_range | 0.4278584823486066 | 576 | 4.850978145444739e-27 | 2.4254890727223696e-25 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|teacher_entropy\|edit_similarity | -0.9802023908617123 | 576 | 0.0 | 0.0 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|student_margin\|curve_utility_mae | 0.661945417670507 | 576 | 6.866569211355347e-74 | 4.325938603153869e-72 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|student_margin\|ssi_mean_range | 0.6522938741271895 | 576 | 4.225077469285425e-71 | 2.6195480309569634e-69 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|student_margin\|edit_similarity | -0.4841890795048551 | 576 | 3.4438484315660097e-35 | 1.8596781530456453e-33 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|teacher_margin\|curve_utility_mae | 0.4634427536585835 | 576 | 5.202739525785481e-32 | 2.6533971581505963e-30 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|teacher_margin\|ssi_mean_range | 0.4194801651241976 | 576 | 5.925646603015533e-26 | 2.7850539034173005e-24 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|teacher_margin\|edit_similarity | -0.951795560807986 | 576 | 8.796370222774147e-297 | 6.2454228581696445e-295 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|student_teacher_jsd\|curve_utility_mae | 0.7052879712656671 | 576 | 8.247162254288896e-88 | 5.6080703329164494e-86 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|student_teacher_jsd\|ssi_mean_range | 0.6838150411473242 | 576 | 1.3065218185574233e-80 | 8.623044002478995e-79 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|student_teacher_jsd\|edit_similarity | -0.6449945526944336 | 576 | 4.659485515234346e-69 | 2.7956913091406083e-67 | Holm | POSTHOC_DERIVED |
| CORE | preupdate\|development\|kd_loss\|curve_utility_mae | 0.7052879712656671 | 576 | 8.247162254288896e-88 | 5.6080703329164494e-86 | Holm | POSTHOC_DERIVED |
