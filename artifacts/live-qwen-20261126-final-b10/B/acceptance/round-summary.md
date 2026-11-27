# 成员 5 轮次验收汇总

生成时间：2026-11-26T07:05:48+00:00

| dataset_key | round_index | action | selected_plan | metric_name | baseline_metric | candidate_metric | delta | gate_reasons | parent_checkpoint_sha256 | candidate_checkpoint_sha256 | model_call_ids | history_ids | platform_ack | final_action | robustness_status | cpu_seconds | tokens | label_quota | selected_artifact_id | runtime_status | evidence_status | acceptance_status | swanlab_url |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | 1 | adaptive_update | pruned-recent | rmse | 681.1598326043113 | 463.43933574495327 | 217.72049685935804 | ["rmse: baseline=681.159833, candidate=463.439336, improvement=+217.720497, min_delta=0.001000", "auxiliary metric accepted: mae before=563.105841, after=386.666306, regression=-176.439536", "candidate passed the primary and auxiliary metric gates", "[robustness] status=robust; full_delta=+217.720497; fold_deltas=+202.228479,+232.902151; reason=all validation folds improved"] | sha256:c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4 | sha256:5ce1a21af33a197a375112dc763ad95a3340c5c45f1a76eba070db78f3d94bc4 | ["pytrio-qwen-20af1eab-435c-4741-9532-129e83aa66e1"] | [] | {"accepted": true, "ack_id": null, "received": true, "source": "rnd.finish"} | promote | robust | 6.759075999999999 | 1342 | 0 | model-2 | pass | pending | pending |  |
| B | 2 | no_update |  | rmse | 463.43933574495327 |  |  | [] | sha256:5ce1a21af33a197a375112dc763ad95a3340c5c45f1a76eba070db78f3d94bc4 |  | ["pytrio-qwen-9b6fde83-2dbc-473c-b76e-d2757ea35e7d"] | ["round-record-23ebecbca3914692b3affcd0e77e5b7e"] | {"accepted": true, "ack_id": null, "received": true, "source": "rnd.finish"} | no_update | not_recorded | 10.283919 | 3214 | 0 | model-2 | pass | pending | pending |  |
| B | 3 | no_update |  | rmse | 463.43933574495327 |  |  | [] | sha256:5ce1a21af33a197a375112dc763ad95a3340c5c45f1a76eba070db78f3d94bc4 |  | ["pytrio-qwen-0f0cb5b1-0c66-4888-8618-826bb2841520"] | ["round-record-23ebecbca3914692b3affcd0e77e5b7e", "round-record-41008de621a64aaf8a41356f73695fb2"] | {"accepted": true, "ack_id": null, "received": true, "source": "rnd.finish"} | no_update | not_recorded | 14.37638 | 5403 | 0 | model-2 | pass | pending | pending |  |
| B | 4 | no_update |  | rmse | 463.43933574495327 |  |  | [] | sha256:5ce1a21af33a197a375112dc763ad95a3340c5c45f1a76eba070db78f3d94bc4 |  | ["pytrio-qwen-06052b68-770e-4db6-811b-9e66627893ea"] | ["round-record-23ebecbca3914692b3affcd0e77e5b7e", "round-record-41008de621a64aaf8a41356f73695fb2", "round-record-f302c83fdd994f91ae039300387bdbbb"] | {"accepted": true, "ack_id": null, "received": true, "source": "rnd.finish"} | no_update | not_recorded | 18.545736999999995 | 7900 | 0 | model-2 | pass | pending | pending |  |
| B | 5 | no_update |  | rmse | 463.43933574495327 |  |  | [] | sha256:5ce1a21af33a197a375112dc763ad95a3340c5c45f1a76eba070db78f3d94bc4 |  | ["pytrio-qwen-aa561798-0424-4117-8f43-14fc2b4a4f9a"] | ["round-record-23ebecbca3914692b3affcd0e77e5b7e", "round-record-41008de621a64aaf8a41356f73695fb2", "round-record-f302c83fdd994f91ae039300387bdbbb", "round-record-71cecdc68b7542b291153007fc2665d3"] | {"accepted": true, "ack_id": null, "received": true, "source": "rnd.finish"} | no_update | not_recorded | 22.606426999999996 | 10659 | 0 | model-2 | pass | pending | pending |  |
| B | 6 | no_update |  | rmse | 463.43933574495327 |  |  | [] | sha256:5ce1a21af33a197a375112dc763ad95a3340c5c45f1a76eba070db78f3d94bc4 |  | ["pytrio-qwen-0ab3c64d-43bf-4fff-9c20-3244f68a838e"] | ["round-record-23ebecbca3914692b3affcd0e77e5b7e", "round-record-41008de621a64aaf8a41356f73695fb2", "round-record-f302c83fdd994f91ae039300387bdbbb", "round-record-71cecdc68b7542b291153007fc2665d3", "round-record-db664c3b57c84148821e6c6a0862fdd5"] | {"accepted": true, "ack_id": null, "received": true, "source": "rnd.finish"} | no_update | not_recorded | 26.680837999999994 | 13193 | 0 | model-2 | pass | pending | pending |  |
| B | 7 | no_update |  | rmse | 463.43933574495327 |  |  | [] | sha256:5ce1a21af33a197a375112dc763ad95a3340c5c45f1a76eba070db78f3d94bc4 |  | ["pytrio-qwen-c3cdd65e-05bd-4e62-b4f7-2db52ab37217"] | ["round-record-23ebecbca3914692b3affcd0e77e5b7e", "round-record-41008de621a64aaf8a41356f73695fb2", "round-record-f302c83fdd994f91ae039300387bdbbb", "round-record-71cecdc68b7542b291153007fc2665d3", "round-record-db664c3b57c84148821e6c6a0862fdd5", "round-record-5cae5ceb5d90458c977f7e0f04727733"] | {"accepted": true, "ack_id": null, "received": true, "source": "rnd.finish"} | no_update | not_recorded | 30.760616 | 15632 | 0 | model-2 | pass | pending | pending |  |
| B | 8 | no_update |  | rmse | 463.43933574495327 |  |  | [] | sha256:5ce1a21af33a197a375112dc763ad95a3340c5c45f1a76eba070db78f3d94bc4 |  | ["pytrio-qwen-babc2d3c-1607-44c7-aa3c-3006d1baf4ac"] | ["round-record-23ebecbca3914692b3affcd0e77e5b7e", "round-record-41008de621a64aaf8a41356f73695fb2", "round-record-f302c83fdd994f91ae039300387bdbbb", "round-record-71cecdc68b7542b291153007fc2665d3", "round-record-db664c3b57c84148821e6c6a0862fdd5", "round-record-5cae5ceb5d90458c977f7e0f04727733", "round-record-1445a5c5a7e141e8838f623d53e3c85f"] | {"accepted": true, "ack_id": null, "received": true, "source": "rnd.finish"} | no_update | not_recorded | 34.906594 | 18078 | 0 | model-2 | pass | pending | pending |  |
| B | 9 | no_update |  | rmse | 463.43933574495327 |  |  | [] | sha256:5ce1a21af33a197a375112dc763ad95a3340c5c45f1a76eba070db78f3d94bc4 |  | ["pytrio-qwen-40f668ef-f05d-45db-b9d2-8424540bb93c"] | ["round-record-23ebecbca3914692b3affcd0e77e5b7e", "round-record-41008de621a64aaf8a41356f73695fb2", "round-record-f302c83fdd994f91ae039300387bdbbb", "round-record-71cecdc68b7542b291153007fc2665d3", "round-record-db664c3b57c84148821e6c6a0862fdd5", "round-record-5cae5ceb5d90458c977f7e0f04727733", "round-record-1445a5c5a7e141e8838f623d53e3c85f", "round-record-ae46b5da285746138d3acd5faefc9570"] | {"accepted": true, "ack_id": null, "received": true, "source": "rnd.finish"} | no_update | not_recorded | 39.064572 | 20529 | 0 | model-2 | pass | pending | pending |  |
| B | 10 | no_update |  | rmse | 463.43933574495327 |  |  | [] | sha256:5ce1a21af33a197a375112dc763ad95a3340c5c45f1a76eba070db78f3d94bc4 |  | ["pytrio-qwen-015b34c3-4017-4222-9615-b5b33b78eb16"] | ["round-record-23ebecbca3914692b3affcd0e77e5b7e", "round-record-41008de621a64aaf8a41356f73695fb2", "round-record-f302c83fdd994f91ae039300387bdbbb", "round-record-71cecdc68b7542b291153007fc2665d3", "round-record-db664c3b57c84148821e6c6a0862fdd5", "round-record-5cae5ceb5d90458c977f7e0f04727733", "round-record-1445a5c5a7e141e8838f623d53e3c85f", "round-record-ae46b5da285746138d3acd5faefc9570", "round-record-f8d8fbfa685943dd9725f0da9ab78658"] | {"accepted": true, "ack_id": null, "received": true, "source": "rnd.finish"} | no_update | not_recorded | 43.214074 | 22984 | 0 | model-2 | pass | pending | pending |  |

## 未通过或需注意的记录

### B / round 1
- PENDING `SWANLAB_OFFLINE`: offline run is valid; public SwanLab evidence has not been exported

### B / round 2
- PENDING `SWANLAB_OFFLINE`: offline run is valid; public SwanLab evidence has not been exported

### B / round 3
- PENDING `SWANLAB_OFFLINE`: offline run is valid; public SwanLab evidence has not been exported

### B / round 4
- PENDING `SWANLAB_OFFLINE`: offline run is valid; public SwanLab evidence has not been exported

### B / round 5
- PENDING `SWANLAB_OFFLINE`: offline run is valid; public SwanLab evidence has not been exported

### B / round 6
- PENDING `SWANLAB_OFFLINE`: offline run is valid; public SwanLab evidence has not been exported

### B / round 7
- PENDING `SWANLAB_OFFLINE`: offline run is valid; public SwanLab evidence has not been exported

### B / round 8
- PENDING `SWANLAB_OFFLINE`: offline run is valid; public SwanLab evidence has not been exported

### B / round 9
- PENDING `SWANLAB_OFFLINE`: offline run is valid; public SwanLab evidence has not been exported

### B / round 10
- PENDING `SWANLAB_OFFLINE`: offline run is valid; public SwanLab evidence has not been exported

## 分类与回归详细指标

### B / round 1 详细指标

baseline worst batch: index=1, samples=256, RMSE=1064.972765476307, MAE=1055.436918547042

candidate worst batch: index=0, samples=256, RMSE=701.1481068358162, MAE=630.0411495989097
