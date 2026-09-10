# Variance Decomposition

VLM-Forge 3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL. V34-CP05 failed its frozen cross-state replication gate. This Advanced Analysis Supplement is post-hoc diagnostic work and does not revise, reopen, or re-authorize V3.4.

## Balanced decomposition

| scope | term | sum_squares | df | mean_square | variance_fraction | n_candidates | evidence_class |
| --- | --- | --- | --- | --- | --- | --- | --- |
| overall | candidate | 19.109223577153774 | 255 | 0.0749381316751128 | 0.4289577926297126 | 256 | POSTHOC_DERIVED |
| overall | state | 0.1645698984111377 | 2 | 0.0822849492055688 | 0.0036942129056534 | 256 | POSTHOC_DERIVED |
| overall | eta | 0.4818963141715269 | 3 | 0.1606321047238423 | 0.0108174556840996 | 256 | POSTHOC_DERIVED |
| overall | candidate_x_state | 9.92053429398571 | 510 | 0.0194520280274229 | 0.2226930087072281 | 256 | POSTHOC_DERIVED |
| overall | candidate_x_eta | 9.461812169678607 | 765 | 0.0123683819211485 | 0.2123957598902516 | 256 | POSTHOC_DERIVED |
| overall | state_x_eta | 0.0920015228910156 | 6 | 0.0153335871485026 | 0.0020652210184554 | 256 | POSTHOC_DERIVED |
| overall | candidate_x_state_x_eta | 5.317989804709291 | 1530 | 0.0034758103298753 | 0.1193765491645991 | 256 | POSTHOC_DERIVED |
| development | candidate | 16.106789405394345 | 191 | 0.0843287403423787 | 0.4417435529629158 | 192 | POSTHOC_DERIVED |
| development | state | 0.1732270768303798 | 2 | 0.0866135384151899 | 0.0047509123303495 | 192 | POSTHOC_DERIVED |
| development | eta | 0.4571398543562542 | 3 | 0.1523799514520847 | 0.0125374820755184 | 192 | POSTHOC_DERIVED |
| development | candidate_x_state | 7.482919697023721 | 382 | 0.0195887950183867 | 0.2052259733645231 | 192 | POSTHOC_DERIVED |
| development | candidate_x_eta | 8.150236133695579 | 573 | 0.0142237977900446 | 0.2235277420327875 | 192 | POSTHOC_DERIVED |
| development | state_x_eta | 0.0940012156760018 | 6 | 0.0156668692793336 | 0.0025780700268945 | 192 | POSTHOC_DERIVED |
| development | candidate_x_state_x_eta | 3.997541685107773 | 1146 | 0.0034882562697275 | 0.109636267207011 | 192 | POSTHOC_DERIVED |
| development\|charts | candidate | 0.40360828431191 | 23 | 0.0175481862744308 | 0.5261519997712221 | 24 | POSTHOC_DERIVED |
| development\|charts | state | 2.459127131336847e-05 | 2 | 1.2295635656684234e-05 | 3.205768335628709e-05 | 24 | POSTHOC_DERIVED |
| development\|charts | eta | 0.0096265082412033 | 3 | 0.0032088360804011 | 0.0125493126845954 | 24 | POSTHOC_DERIVED |
| development\|charts | candidate_x_state | 0.0676291771466813 | 46 | 0.0014701995031887 | 0.0881627760918548 | 24 | POSTHOC_DERIVED |
| development\|charts | candidate_x_eta | 0.2272234982047628 | 69 | 0.0032930941768806 | 0.2962131914097601 | 24 | POSTHOC_DERIVED |
| development\|charts | state_x_eta | 0.001067685976952 | 6 | 0.0001779476628253 | 0.0013918572381603 | 24 | POSTHOC_DERIVED |
| development\|charts | candidate_x_state_x_eta | 0.0579147151692974 | 138 | 0.0004196718490528 | 0.0754988051210508 | 24 | POSTHOC_DERIVED |
| development\|counting | candidate | 0.5142850668318742 | 23 | 0.022360220297038 | 0.1565740306600138 | 24 | POSTHOC_DERIVED |
| development\|counting | state | 0.3976505606128948 | 2 | 0.1988252803064474 | 0.1210646683811434 | 24 | POSTHOC_DERIVED |
| development\|counting | eta | 0.0310403896031891 | 3 | 0.0103467965343963 | 0.0094502431178258 | 24 | POSTHOC_DERIVED |
| development\|counting | candidate_x_state | 1.2120224064781988 | 46 | 0.0263483131843086 | 0.3690000851115119 | 24 | POSTHOC_DERIVED |
| development\|counting | candidate_x_eta | 0.2904490896321809 | 69 | 0.0042094070961185 | 0.0884271926178814 | 24 | POSTHOC_DERIVED |
| development\|counting | state_x_eta | 0.2270800782060203 | 6 | 0.0378466797010033 | 0.0691345042280433 | 24 | POSTHOC_DERIVED |
| development\|counting | candidate_x_state_x_eta | 0.6120852187164991 | 138 | 0.0044354001356268 | 0.1863492758835801 | 24 | POSTHOC_DERIVED |
| development\|diagram_reasoning | candidate | 0.3354649093327939 | 23 | 0.0145854308405562 | 0.5416006518851446 | 24 | POSTHOC_DERIVED |
| development\|diagram_reasoning | state | 0.002096442313037 | 2 | 0.0010482211565185 | 0.003384659592679 | 24 | POSTHOC_DERIVED |
| development\|diagram_reasoning | eta | 0.0064868608998383 | 3 | 0.0021622869666127 | 0.010472892974196 | 24 | POSTHOC_DERIVED |
| development\|diagram_reasoning | candidate_x_state | 0.0619172550021 | 46 | 0.0013460272826543 | 0.0999640342078481 | 24 | POSTHOC_DERIVED |
| development\|diagram_reasoning | candidate_x_eta | 0.1719274602092627 | 69 | 0.0024917023218733 | 0.2775730693010259 | 24 | POSTHOC_DERIVED |
| development\|diagram_reasoning | state_x_eta | 0.0037528022127065 | 6 | 0.000625467035451 | 0.0060588158947543 | 24 | POSTHOC_DERIVED |
| development\|diagram_reasoning | candidate_x_state_x_eta | 0.0377495904848143 | 138 | 0.0002735477571363 | 0.0609458761443519 | 24 | POSTHOC_DERIVED |
| development\|geometry | candidate | 1.6501413724195575 | 23 | 0.0717452770617199 | 0.5338452276666099 | 24 | POSTHOC_DERIVED |
| development\|geometry | state | 0.01019324563493 | 2 | 0.005096622817465 | 0.0032976662652012 | 24 | POSTHOC_DERIVED |
| development\|geometry | eta | 0.0569516797112859 | 3 | 0.0189838932370953 | 0.0184247137424884 | 24 | POSTHOC_DERIVED |
| development\|geometry | candidate_x_state | 0.3562253667093029 | 46 | 0.0077440297110718 | 0.1152441937218442 | 24 | POSTHOC_DERIVED |
| development\|geometry | candidate_x_eta | 0.8762619676547836 | 69 | 0.012699448806591 | 0.2834837532328241 | 24 | POSTHOC_DERIVED |

## MixedLM robustness

| scope | status | converged | singular_or_boundary | candidate_random_intercept_variance | candidate_state_variance | candidate_eta_variance | residual_variance | warnings | evidence_class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| overall | CONVERGED | True | True | 0.0038878983585594 | 0.0029488628961534 | 0.0039822117124912 | 0.0035220509102164 | The MLE may be on the boundary of the parameter space. | POSTHOC_SENSITIVITY |
| development | CONVERGED | True | True | 0.0045057230447354 | 0.0035574251046309 | 0.0040092633990104 | 0.0035516666323093 | The MLE may be on the boundary of the parameter space. | POSTHOC_SENSITIVITY |
| sealed_replication | CONVERGED | True | True | 0.0020544256866836 | 0.0011262134099917 | 0.0039079679297563 | 0.0034334579397511 | The MLE may be on the boundary of the parameter space. | POSTHOC_SENSITIVITY |

Candidate × state variation is compared with the state main effect descriptively. Convergence and boundary findings are reported rather than forced.
