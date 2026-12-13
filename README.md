# KITTI 2D object detection: fine-tuning a pretrained Faster R-CNN

I fine-tuned a Faster R-CNN (MobileNetV3-Large FPN from torchvision, already trained on COCO) to detect cars, pedestrians and cyclists in KITTI street images. I compared it with the same model before fine-tuning, then looked at where the fine-tuned model still fails. I ran everything on my Mac using the Apple GPU (MPS). Training took about 20 minutes.

## Results

These numbers are on my validation split of 375 images. I use COCO-style mAP (IoU 0.5 to 0.95) with no score threshold.

| | Pretrained, no fine-tuning | Fine-tuned, 10 epochs |
| --- | --- | --- |
| mAP | 0.189 | 0.392 |
| AP at IoU 0.5 | 0.412 | 0.694 |
| AP at IoU 0.75 | 0.149 | 0.395 |
| AP small objects | 0.049 | 0.132 |
| AP large objects | 0.314 | 0.599 |
| Car AP | 0.356 | 0.540 |
| Pedestrian AP | 0.205 | 0.277 |
| Cyclist AP | 0.007 | 0.360 |
| Car and Pedestrian mean | 0.281 | 0.409 |

The overall mAP roughly doubles, but more than half of that gain comes from Cyclist, which the pretrained model barely handles. I mapped COCO's "bicycle" to Cyclist, and a bicycle without a rider is not the same thing. For Car and Pedestrian, which COCO does have classes for, the mean goes from 0.281 to 0.409.

Validation mAP after each epoch: 0.304, 0.337, 0.333, 0.360, 0.393, 0.382, 0.366, 0.379, 0.396, 0.392. I report the last epoch (0.392) and not the best one (0.396 at epoch 9), so I'm not picking the number using the validation set.

## What is in the repo

| File | Purpose |
| --- | --- |
| `check_env.py` | Checks the environment and the GPU backend |
| `kitti_labels.py` | Parses KITTI label files |
| `make_subset.py` | Extracts every 4th training image and makes the 80/20 train/val split (seed 42) |
| `visualize.py` | Draws ground-truth boxes on sample images |
| `kitti_dataset.py` | PyTorch `Dataset` for the three classes, plus the collate function |
| `baseline_demo.py`, `eval_baseline.py` | The pretrained model on one image, and its mAP on the full val split |
| `model.py` | Builds the detector and replaces the final prediction layer |
| `train.py` | Fine-tuning loop with per-epoch validation |
| `eval_utils.py` | Shared evaluation function and mAP printing |
| `save_val_preds.py` | Runs the trained model once and caches its predictions |
| `error_analysis.py`, `plots.py` | Labels every prediction and every real object, slices the results, draws the figures |
| `results/` | Logs, tables and figures from every run |

## Reproduce

1. Download the KITTI 2D object detection "left color images" (`data_object_image_2.zip`) and "training labels" (`data_object_label_2.zip`) from cvlibs.net. Put the image zip in `data/` and unzip the labels there, so `data/training/label_2/` exists. The data isn't in this repo.
2. Make a virtual environment with Python 3.14 and run `pip install -r requirements.txt`. The main versions are torch 2.15.0, torchvision 0.29.2, torchmetrics 1.9.0 and pycocotools 2.0.11.
3. Run these in order: `make_subset.py`, `eval_baseline.py`, `train.py`, `save_val_preds.py`, `error_analysis.py`, `plots.py`.

## Design decisions

- I fine-tuned instead of training from scratch. About 1,500 training images is far too few to train a detector from zero, and the pretrained backbone already knows edges, shapes and objects.
- I used the MobileNetV3-Large FPN backbone because it's much smaller than the ResNet-50 version, so it trains on my Mac.
- I only replaced the final prediction layer. It now gives 4 class scores (background plus Car, Pedestrian, Cyclist) and 16 box offsets. Everything before it starts from the COCO weights.
- For training I used SGD with learning rate 0.005, momentum 0.9, weight decay 0.0005, batch size 4 and seed 42. There's no learning-rate schedule, no augmentation, no hyperparameter search, and it's a single run.
- For data I took every 4th frame of the 7,481 KITTI training images, 1,871 in total. I split them at random into 1,496 train and 375 validation images. I don't use KITTI's other classes (Van, Truck, Tram, Misc, Person_sitting) or its DontCare regions as labels.
- For evaluation I use torchmetrics `MeanAveragePrecision` with no score threshold, because mAP needs the full ranked list of predictions. For the pretrained baseline I map COCO car to Car, person to Pedestrian and bicycle to Cyclist.

## Error analysis

I ran the fine-tuned model on the validation set and kept the predictions with a score of at least 0.5. I match each prediction to a real object at IoU 0.5 or higher, highest score first, with one prediction per object. Every prediction gets one label: correct, wrong class, loose box (right class, overlap between 0.1 and 0.5), duplicate, or false alarm. Every real object is either found or missed.

```
score >= 0.5, IoU >= 0.5
class          GT  missed      correct  wrong class    loose box    duplicate  false alarm  precision  recall
Car          1388     314         1074            0           35           13           34       0.93    0.77
Pedestrian    268     128          140            3           20            5            5       0.81    0.52
Cyclist        92      41           51            1            5            1            3       0.84    0.55

why objects were missed
Car {'never detected': 142, 'found below 0.5': 138, 'box taken by a neighbour': 34}
Pedestrian {'box taken by a neighbour': 18, 'never detected': 69, 'found below 0.5': 41}
Cyclist {'never detected': 27, 'found below 0.5': 13, 'box taken by a neighbour': 1}

recall by box height (found/total)
class                 <25px         25-40px          >=40px
Car            99/219 (45%)   292/392 (74%)   683/777 (88%)
Pedestrian         0/7 (0%)      4/13 (31%)   136/248 (55%)
Cyclist           1/7 (14%)       3/9 (33%)     47/76 (62%)

recall by occlusion (found/total)
class               level 0         level 1         level 2         level 3
Car           577/648 (89%)   330/423 (78%)   144/282 (51%)     23/35 (66%)
Pedestrian    110/167 (66%)     25/72 (35%)      4/27 (15%)       1/2 (50%)
Cyclist         40/59 (68%)     10/21 (48%)        0/4 (0%)       1/8 (12%)

recall by truncation (found/total)
class                     0           <=0.3            >0.3
Car          919/1197 (77%)     43/45 (96%)   112/146 (77%)
Pedestrian    121/239 (51%)     13/14 (93%)      6/15 (40%)
Cyclist         50/87 (57%)        0/1 (0%)       1/4 (25%)
```

Why objects were missed, by object height (all classes together):

```
misses by cause and height
                               <25px   25-40px    >=40px
found below 0.5                   59        47        86
box taken by a neighbour           3        10        40
never detected                    71        58       109
```

![Recall by object height](results/recall_by_height.png)

![What happened to each real object](results/why_missed.png)

The four validation images with the most misses (green: found, red: missed):

![Images with the most misses](results/worst_images.png)

### Findings

1. **Most common mistake.** The biggest mistake my model makes is missing things. At a 0.5 score cutoff it missed 483 objects, and the next biggest mistake, loose boxes, happened only 60 times.
2. **Which objects are missed.** It misses about half of the pedestrians and cyclists, but only about a quarter of the cars. It gets worse when things are smaller or hidden: car recall goes from 88% to 45% as cars get smaller, and for pedestrians at least 40 px tall it goes from 68% to 17% as they get more hidden (only 23 objects in that last group).
3. **What surprised me.** Even when pedestrians were fully visible and at least 40 px tall, the model found only 68% of them, compared to 96% for cars. So size and hiding don't explain everything. It could be their thin shape or having fewer examples, but I haven't tested that.
4. **What I would try first with one more week.** First I would raise the NMS threshold, because it needs no retraining and might bring back people whose boxes get removed when they overlap. Then I would retrain with bigger images, raising both min_size and max_size, to help with objects under 25 px, which are mostly cars and make up 133 of the 483 misses.

## Failure log

| What went wrong | Cause | What I did |
| --- | --- | --- |
| The pretrained baseline gave 8,604 Car predictions for 1,388 labelled cars | Not a bug. mAP uses no score threshold, so every low-confidence detection is kept | Kept it for mAP, and only used the 0.5 score cutoff in the error analysis |
| The four worst images are all crowded: 30 misses, 24 of them pedestrians, 28 at least 40 px tall | 21 of the 30 are partly or mostly hidden, it looks like by other people, but 9 are not hidden at all | Noted it as a limitation, not fixed yet |

## Limitations

- I don't have a separate test set. I used the validation set to watch every epoch and to report the final score. I report the last epoch and not the best, and I didn't tune anything on it, but it's still the same data.
- Train and validation may leak into each other. KITTI frames come from continuous drives, so neighbouring frames look almost the same. I took every 4th frame and split at random, so near-copies can end up on both sides, which could make my scores look better than they would on a new drive. I didn't split by drive sequence.
- It's one run with one seed. Over the last six epochs the validation mAP moves between 0.366 and 0.396, so differences of about 0.01 are noise.
- The model doesn't handle crowded scenes well. In the four worst images (30 misses, 24 of them pedestrians), 21 of the 30 missed objects are partly or mostly hidden, it looks like by other people. I haven't fixed this.
- The validation set is small. There are 268 Pedestrians and 92 Cyclists, so percentages in buckets with fewer than about 30 objects aren't reliable.
- You can't compare these numbers with the KITTI leaderboard. I use COCO-style mAP on my own split, not KITTI's official metric and difficulty levels.
- Unlabelled objects count as false alarms. Vans, trucks and objects inside DontCare regions have no label here, so if the model correctly detects one, it's scored as a false alarm.
- The baseline's Cyclist score isn't a fair test. COCO has no "cyclist" class, so the 0.007 mostly comes from how I mapped the classes.

## How this was built

I built this with AI help. Claude helped write and explain the code step by step. I ran, debugged and committed every step, and the findings in the error analysis are my own.
