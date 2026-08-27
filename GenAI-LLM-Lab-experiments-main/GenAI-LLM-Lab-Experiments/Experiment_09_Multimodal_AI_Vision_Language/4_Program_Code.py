from transformers import BlipProcessor, BlipForConditionalGeneration, BlipForQuestionAnswering
from PIL import Image
import requests

def main():
    # Sample image URL (dog in field)
    image_url = "https://images.unsplash.com/photo-1519125323398-675f0ddb6308"
    print(f"Fetching sample image from: {image_url}")
    raw_image = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")

    print("
" + "="*60)
    print("1. IMAGE CAPTIONING (BLIP)")
    print("="*60)
    cap_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    cap_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    
    cap_inputs = cap_processor(raw_image, return_tensors="pt")
    caption_ids = cap_model.generate(**cap_inputs, max_new_tokens=30)
    caption = cap_processor.decode(caption_ids[0], skip_special_tokens=True)
    print("Generated Caption:", caption)

    print("
" + "="*60)
    print("2. VISUAL QUESTION ANSWERING (BLIP VQA)")
    print("="*60)
    vqa_processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
    vqa_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
    
    question = "What animal is in the picture?"
    vqa_inputs = vqa_processor(raw_image, question, return_tensors="pt")
    answer_ids = vqa_model.generate(**vqa_inputs)
    answer = vqa_processor.decode(answer_ids[0], skip_special_tokens=True)
    
    print("Question:", question)
    print("Answer:", answer)

if __name__ == "__main__":
    main()
