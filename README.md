# Custom model based VIT and CIFAR10 dataset


## Core Workflow
1. Download the CIFAR10 data set using datasets with default cache location of ~/.cache/huggingface/datasets. 
2. Transfom the dataset using the processor of ViTImageProcessor
3. Filter CIFAR10 dataset for only the selected classes using CIFAR10TransportationSubset.
4. Train and test with the filtered dataset 
5. Save the trained model.


## Dependencies
*transformers*: This is the core library by Hugging Face. It provides the pre-trained model architectures (like DistilBERT, GPT, etc.) and the tools to load, use, and fine-tune them.

*accelerate*: This library acts as a "hardware abstraction layer." It handles the tricky details of running your code across different hardware (CPU, GPU, or Apple's MPS) automatically, so you don't have to manually manage devices in your code.

*datasets*: This makes data handling efficient. Instead of loading a 50GB file into your RAM, it uses memory-mapping to stream data from your disk, ensuring your training process doesn't crash your computer.

*scikit-learn*: Print the confusion_matrix and classification_report leveraging the compute_metrics of trainer.

*pandas*: The "Swiss Army Knife" for data. In your script, you use it to organize your logs and training history into a table (DataFrame) for easy viewing or exporting.