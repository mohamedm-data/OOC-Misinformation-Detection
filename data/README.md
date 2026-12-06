# Data

The full datasets are too large to store in this repository (about 2.6 GB for NewsCLIPpings and 91 GB for the
VisualNews images), so this folder holds **links to the original sources** and a **small sample** with the same
file names and formats that the code reads.

## Original data sources

| Dataset | What is used | Where to get it |
|---|---|---|
| NewsCLIPpings (Luo, Darrell and Rohrbach, EMNLP 2021) | Annotations for five subsets, metadata (captions, image paths) and precomputed CLIP ViT-B/32 image and caption embeddings | Hugging Face model repo [`g-luo/news-clippings`](https://huggingface.co/g-luo/news-clippings) (project page: [github.com/g-luo/news_clippings](https://github.com/g-luo/news_clippings)) |
| VisualNews (Liu et al., EMNLP 2021) | Source news images, only for the embedding reproduction experiment (steps 4 and 6) | [cs.rice.edu/~vo9/visualnews](https://www.cs.rice.edu/~vo9/visualnews/) (`origin.tar`; only the first 1.5 GiB is streamed) |

`codes/01_download_newsclippings.sh` downloads NewsCLIPpings into `data/news_clippings/`, and
`codes/02_prep_data.py` builds the curated subset in `data/curated/`. Neither is committed.

## Layout the code expects

```
data/
├── news_clippings/
│   ├── data/<subset>/{train,val,test}.json               annotations: id, image_id, falsified, similarity_score, source_dataset
│   ├── metadata/{train,val,test}.json                    caption id -> caption, image_path, article paths
│   └── embeddings/
│       ├── clip_image_embeddings/clip_image_embeddings_{split}.pkl   image_id -> 512-d CLIP ViT-B/32 vector
│       └── clip_text_embeddings/clip_text_embeddings_{split}.pkl     caption id -> 512-d CLIP ViT-B/32 vector
├── curated/{train,val,test}.parquet                      curated 24k subset (19,200 / 2,400 / 2,400 pairs)
├── full_export/                                          float16 export of the full split (made by step 8)
└── visualnews_partial/                                   partial VisualNews archive (steps 4 and 6)
```

The five `<subset>` folders are `merged_balanced`, `person_sbert_text_text`, `scene_resnet_place`,
`semantics_clip_text_image` and `semantics_clip_text_text`.

## Sample (`data/sample/`)

`data/sample/` mirrors the layout above for **104 test pairs**: 13 genuine and 13 falsified pairs for each of the
four mismatch types, drawn at random (seed 5500) from the curated test split.

| File | Contents |
|---|---|
| `curated/test.parquet` | 104 rows: `id`, `image_id`, `falsified`, `method`, `source_dataset`, `similarity_score`, `caption`, `image_path` |
| `news_clippings/data/merged_balanced/test.json` | the matching NewsCLIPpings annotations |
| `news_clippings/metadata/test.json` | caption and image metadata for those ids |
| `news_clippings/embeddings/clip_image_embeddings/clip_image_embeddings_test.pkl` | 512-d CLIP image embeddings for those images |
| `news_clippings/embeddings/clip_text_embeddings/clip_text_embeddings_test.pkl` | 512-d CLIP caption embeddings for those captions |

To try the loaders without the full download, copy the sample into place and load the test split:

```bash
cp -r data/sample/* data/
cd codes && python -c "import common; df, I, T = common.load_split('test'); print(df.shape, I.shape, T.shape)"
# (104, 10) (104, 512) (104, 512)
```

The sample is only for inspecting the data structure. All reported results use the full datasets.
NewsCLIPpings and VisualNews keep their own licenses and terms of use, and the captions and images belong to
their original news publishers.
