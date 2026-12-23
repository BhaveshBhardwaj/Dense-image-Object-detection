# Vision-Language Grounding Transformer (VL-GTR)

Finds the object in an image that a phrase describes. Given a photo and "the man in the red shirt",
it predicts that man's bounding box.

It was built for the problem "Scene Localization in Dense Images via Natural Language Queries".

## Status

The code is complete and tested, but **no trained weights are included, and no accuracy has been
measured on Flickr30k Entities with this version**. You need to train it before use, realistically
on a GPU.

## How it works

1. **Image**: DINOv2 (`vit_small_patch14_reg4_dinov2.lvd142m`, from `timm`) turns a 518 x 518 image
   into a 37 x 37 grid of features. Each cell gets a 2D position encoding
2. **Phrase**: RoBERTa (`roberta-base`) gives one feature per token
3. **Fusion**: a transformer encoder mixes both, and a decoder with 10 learned queries reads the
   result, as in [DETR](https://arxiv.org/abs/2005.12872)
4. **Output**: each query predicts a box and an object / no-object score. The best score wins

Training has two stages. The new layers are trained first with both backbones frozen. Then
everything is fine-tuned, with a lower learning rate for the backbones.

## Use it

```bash
pip install -r requirements.txt
```

Get the [Flickr30k images](https://shannon.cs.illinois.edu/DenotationGraph/) and the
[Flickr30k Entities annotations](https://github.com/BryanPlummer/flickr30k_entities), then:

```bash
python -m vl_gtr train --images flickr30k_images --annotations Annotations --sentences Sentences
python -m vl_gtr predict photo.jpg "a man in a white shirt" --output prediction.png
```

Add `--limit 5000` for a quick trial. The most accurate model on the validation images is saved to
`models/vl_gtr.pt`. Training reports the mean IoU and Acc@0.5, the share of boxes with an IoU of at
least 0.5.

## Differences from the original notebook

The Kaggle notebook is kept in `notebooks/`. The package fixes these problems in it:

- Position encodings were created but never passed to the model, so it could not tell where a
  feature was in the image. They were also sized for 197 cells, not 1,369
- Phrases about one image could be in both the training and validation sets, which inflates scores.
  The split is now by image
- The learning rate schedule stayed attached to an old optimizer after unfreezing the backbone
- Only the first text token was used, and phrases with several boxes were trained with
  contradicting targets

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use tiny stand-ins for DINOv2 and RoBERTa. One trains on generated images with a red and a
blue square, and checks that the phrase and the position are both used.

## Limits

- It always returns a box, even when the object isn't in the image. Check the score
- Phrases that mean several objects ("three dogs") are not supported
