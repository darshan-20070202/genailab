# Experiment 9: Pseudocode

```text
START
    IMPORT BlipProcessor, BlipForConditionalGeneration, BlipForQuestionAnswering, Image, requests

    // 1. Load image
    image = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")

    // 2. Image Captioning
    cap_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    cap_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    inputs = cap_processor(image, return_tensors="pt")
    caption_ids = cap_model.generate(**inputs, max_new_tokens=30)
    caption = cap_processor.decode(caption_ids[0], skip_special_tokens=True)
    PRINT "Caption:", caption

    // 3. Visual Question Answering
    vqa_processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
    vqa_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
    question = "What animal is in the picture?"
    vqa_inputs = vqa_processor(image, question, return_tensors="pt")
    ans_ids = vqa_model.generate(**vqa_inputs)
    answer = vqa_processor.decode(ans_ids[0], skip_special_tokens=True)
    PRINT "Answer:", answer
END
```
