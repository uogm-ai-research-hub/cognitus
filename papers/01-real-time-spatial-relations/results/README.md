# Stored results

The outputs of the original implementation's runs, from which every number of the paper is read
(`../README.md`, "Paper to results"). `SHA256SUMS` lists every file here except this one
(`sha256sum -c SHA256SUMS` from this folder); `../reproduce.sh numbers` checks them and recomputes every derived
number.

## `coco_evaluation/`: the COCO val2017 evaluation

1,000 val2017 images with 2 to 15 annotated objects (5,169 objects), six detectors at confidence 0.5. The relations
of Algorithm 2 are computed on the annotated boxes (the reference) and on each detector's boxes (the
prediction); detections are matched to annotated objects at IoU 0.5, and each relation type is counted as true
positive, false positive or false negative.

| File | Content | In the paper |
|---|---|---|
| `full_results.json` | Per detector: images, annotated, detected and matched objects, match rate, reference and predicted relation counts, mean detection time and frame rate; per relation `tp`, `fp`, `fn`, precision, recall, F1, `gt_count` (tp + fn), `det_count` (tp + fp); `overall` precision, recall and F1 from the counts summed over the seven relations | Table 1, Fig. 2, Section Discussion |
| `model_comparison.csv` | Per detector: images, match rate, detection time (ms), frame rate, overall precision, recall, F1 | Table 1 |
| `per_relation_<detector>.csv` | Per relation: TP, FP, FN, precision, recall, F1 (`ssd` is SSD300, `fasterrcnn` Faster R-CNN) | Fig. 2 (the F1 column) |

Near and overlap are symmetric, so their pairs are counted in both orderings; left-of and right-of, and above and
below, mirror each other and carry the same counts. The match rate is the matched share of the 5,169 annotated
objects, and the frame rate is 1000 divided by the mean detection time in milliseconds.

## `performance/`: latency per module and scaling

| File | Content | In the paper |
|---|---|---|
| `model_benchmark.csv`, `.json` | Per detector, the mean time per image of detection, spatial reasoning and scene representation (ms), their total, the frame rate, and the mean numbers of objects and relations, on a desktop computer | Fig. 3 and its discussion (the range of the reasoning and representation times) |
| `complexity_scaling.csv`, `.json` | Per number of objects n from 2 to 15: the ordered pairs n(n-1), the relations produced, and the reasoning, representation and total time (ms) | Fig. 6 (a) relations and (b) processing time against n |

The detection times of the benchmark come from its own run and differ from those of the COCO evaluation; the paper
reads detection speed from `coco_evaluation/` and the module breakdown from `performance/`.

## `threshold_sensitivity/`: one threshold at a time

| File | Content | In the paper |
|---|---|---|
| `sensitivity_data.json` | Per threshold of Algorithm 2 (`tau_x`, `tau_y`, `lambda_near`, `eta_iou`, `epsilon_contact`, `delta_overlap`): the values swept with the others at their defaults, and precision, recall and F1 at each | Supplementary: no table or figure of the paper |
| `sensitivity_<threshold>.csv` | The same per threshold: value, precision, recall, F1 | Supplementary |
