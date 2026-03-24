from transformers import ViTForImageClassification, ViTImageProcessor, Trainer, TrainingArguments
from datasets import load_dataset, ClassLabel
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm 
from sklearn.metrics import confusion_matrix, classification_report
import torch
import os

MODEL_NAME = 'facebook/deit-small-patch16-224'
DATASET_NAME = 'cifar10'
SAVE_DIR = "model"
IMAGE_DIR = "images"

class CIFAR10TransportationSubset:
    def __init__(self, selected_classes, processor, class_names):
        """
        processor        : HuggingFace image processor (e.g. ViTImageProcessor)
        """
        self.selected_classes = selected_classes
        self.processor = processor

        # Load dataset
        self.dataset = load_dataset("cifar10")

        # Create label remapping (original → new)
        self.label_map = {
            original_label: new_idx
            for new_idx, original_label in enumerate(self.selected_classes)
        }

        # Process splits
        self.filtered_train = self._process_split(self.dataset["train"])
        self.filtered_test = self._process_split(self.dataset["test"])

        # label casting
        if class_names:
            self._cast_labels(class_names)

    # ---------------------------------------------------
    # Filtering + Remapping + Preprocessing
    # ---------------------------------------------------

    def _process_split(self, split):

        # 1 Filter selected labels
        split = split.filter(
            lambda example: example["label"] in self.selected_classes
        )

        # 2 Remap labels
        def remap(example):
            example["label"] = self.label_map[example["label"]]
            return example

        split = split.map(remap)

        # 3 Apply preprocessing
        split = split.map(
            self.pre_process,
            batched=True,
            remove_columns=split.column_names
        )

        # 4 Set PyTorch format
        split.set_format(type="torch")

        return split

    # ---------------------------------------------------
    # Image preprocessing
    # ---------------------------------------------------

    def pre_process(self, examples):
        """
        Resize + normalize images using provided processor.
        Works in batched mode.
        """
        images = examples["img"]

        processed = self.processor(
            images,
            return_tensors="pt"
        )

        return {
            "pixel_values": processed["pixel_values"],
            "label": examples["label"]
        }

    # ---------------------------------------------------
    # Optional: rename label metadata
    # ---------------------------------------------------

    def _cast_labels(self, new_class_names):
        new_features = self.filtered_train.features.copy()

        new_features["label"] = ClassLabel(
            num_classes=len(new_class_names),
            names=new_class_names
        )

        self.filtered_train = self.filtered_train.cast(new_features)
        self.filtered_test = self.filtered_test.cast(new_features)

"""
 Custom model to identify images related to transportation items Airplane/Ship/Automobile/Truck/Horse
"""
class TransportationModel():

    def __init__(self):
        # device used for computation
        self.device = "mps" if torch.mps.is_available else "cpu"

        self.class_names = [
            "airplane",
            "automobile",
            "horse",
            "ship",
            "truck"
        ]

        self.selected_classes = [0, 1, 7, 8, 9] # airplane, automobile, horse, ship, truck

        # Preprocessor (handles image resizing to 224x224, normalization)
        self.processor = ViTImageProcessor.from_pretrained(MODEL_NAME)

        # dataset
        self.dataset = None

        # model: Load pre-trained ViT model, adapt for 5 classes (original is for 1000 ImageNet classes)
        self.model = ViTForImageClassification.from_pretrained(MODEL_NAME,
            num_labels=5,  # CIFAR-10 has 10 classes
            ignore_mismatched_sizes=True  # Allows resizing the classifier head automatically
        )

    def prep_data(self):
        self.dataset = CIFAR10TransportationSubset(self.selected_classes, self.processor, self.class_names)
        print("Summary of dataset", 
            self.dataset.filtered_train, 
            self.dataset.filtered_test)

    def compute_metrics(self,eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)

        # Confusion Matrix
        cm = confusion_matrix(labels, preds)

        print("\nConfusion Matrix:\n", cm)

        print("\nClassification Report:\n")
        print(classification_report(labels, preds, target_names=self.class_names))

        accuracy = (preds == labels).mean()

        return {
            "accuracy": accuracy
        }

    def train(self):
        # Freeze all layers 
        for param in self.model.vit.parameters():
            param.requires_grad = False

        # Set up training (using Hugging Face Trainer for simplicity; or use a custom PyTorch loop if preferred)
        training_args = TrainingArguments(
            output_dir='./results',
            num_train_epochs=4,  # Adjust based on your hardware
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            eval_strategy='epoch',
            save_strategy='epoch',
            learning_rate=2e-5,
            weight_decay=0.01,
            logging_dir='./logs',
            load_best_model_at_end=True,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset.filtered_train.shuffle(seed=42),#.select(range(30)),
            eval_dataset=self.dataset.filtered_test.shuffle(seed=42),#.select(range(10)),
            tokenizer=self.processor,  # Processor acts like a tokenizer for images
            compute_metrics=self.compute_metrics,
        )

        # Train!
        trainer.train()

        # print stats of train & test evaluation
        history = trainer.state.log_history
        df = pd.DataFrame(history)
        print("======= Training stats ======")
        print(df)

        #save the model
        trainer.save_model(SAVE_DIR)

    def is_model_saved(self) -> bool:
        if not os.path.isdir(SAVE_DIR):
            return False
        
        files = set(os.listdir(SAVE_DIR))
        # Check for the essentials (safetensors is now standard)
        has_weights = "model.safetensors" in files or "pytorch_model.bin" in files
        has_config  = "config.json" in files
    
        return has_weights and has_config
       

    def process(self):
        if self.is_model_saved():
            print(f"Saved model found in {SAVE_DIR} → Skipping process")
            return
        self.prep_data()
        self.train()


    # === Inference function for a single image ===
    def predict_single_image(self,image_path):
        # Open image
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Error opening {image_path}: {e}")
            return None, None

        # Preprocess (resize to 224×224, normalize, etc.)
        inputs = self.processor(images=img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)  # [1, 3, 224, 224]

        # prepare model in eval model
        custom_model = ViTForImageClassification.from_pretrained(SAVE_DIR)
        custom_model.to(self.device)
        custom_model.eval() 

        # Run model
        with torch.inference_mode():
            outputs = custom_model(pixel_values)
            logits = outputs.logits  # [1, 10]
            probabilities = torch.softmax(logits, dim=-1)[0]  # [10]
            predicted_class_idx = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_class_idx].item()
            print(logits, probabilities, predicted_class_idx, confidence)
        predicted_label = self.class_names[predicted_class_idx]
        return predicted_label, confidence


    def infer(self):
        if not self.is_model_saved():
            print(f"No saved model found in {SAVE_DIR} → Do Training first")
            return
        
        print(f"Saved model found in {SAVE_DIR} → starting inference")
    
        # Loop thru the data directories
        print(f"Walking through directory: {IMAGE_DIR}\n")
        image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")

        for root, dirs, files in os.walk(IMAGE_DIR):
            for file in tqdm(files, desc="Processing images"):
                if file.lower().endswith(image_extensions):
                    image_path = os.path.join(root, file)
                    
                    pred_label, confidence = self.predict_single_image(image_path)
                    
                    if pred_label is not None:
                        print(f"Image: {file}")
                        print(f"  Predicted: {pred_label} | "
                              f"Confidence: {confidence:.4f}")
                        print("-" * 60)
                    else:
                        print(f"Skipped: {file} (could not process)\n")
        



def main():
    model = TransportationModel()
    model.process()
    model.infer()


if __name__ == "__main__":
    main()
