# Experiment 9: Algorithm and Procedure

## Algorithm

### Part A: Image Captioning
1. Load image from URL using `requests` and `PIL.Image`.
2. Load processor and conditional generation model for `Salesforce/blip-image-captioning-base`.
3. Preprocess raw RGB image into normalized tensor representation.
4. Call `model.generate(**inputs, max_new_tokens=30)`.
5. Decode output tokens to text caption.

### Part B: Visual Question Answering (VQA)
1. Load processor and QA model for `Salesforce/blip-vqa-base`.
2. Supply the image along with a query string: `"What animal is in the picture?"`.
3. Process multimodal inputs into cross-attention tensors.
4. Generate and decode the predicted answer.
