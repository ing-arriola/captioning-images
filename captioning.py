from PIL import Image #archivo local
from transformers import AutoProcessor, BlipForConditionalGeneration
# Autoprocessor = PRE-procesador
# BlipForConditionalGeneration = Modelo

MODEL_NAME= "Salesforce/blip-image-captioning-base"

processor = AutoProcessor.from_pretrained(MODEL_NAME)
model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME)

Image_path = 'sample2.jpg'

image = Image.open(Image_path).convert('RGB')

text = 'the image of'

inputs = processor(images=image,text = text ,return_tensors="pt")

output = model.generate(**inputs, max_length=50)

caption = processor.decode(output[0],skip_special_tokens=True)

print(caption)


