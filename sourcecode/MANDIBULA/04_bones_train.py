# %% [markdown]
# # Train the model using the MANDIBULA dataset images

# %%
import os
import sys
from constants import *

current_path = os.path.abspath('.')
root_path = os.path.dirname(os.path.dirname(current_path))
sys.path.append(root_path)
from sourcecode.unet_model import load_checkpoint


# %%
dataset_to_use = "JAW"
dataset_dir = "..\\..\\datasets\\" + dataset_to_use
model_dir = "..\\..\\models"
start_epoch = 1
n_epochs = 30
start_epoch = 1
color_model = "LAB"
patch_size = (640, 640)


from bones_train import *
from bones_dataloader import *
    
result_file_csv = getDatasetPath() + "\\training\\jaw_training_accuracy_loss.csv"

from constants import *

model = None
#trained_model_version = "OCDC__Size-640x640_Epoch-400_Images-840_Batch-1__random_9_operations_all"
#trained_model_path = "{}\\{}.pth".format(model_dir, trained_model_version)
#model = load_checkpoint(file_path=trained_model_path, img_input_size=patch_size, use_cuda=True)


# %%
augmentation_strategy = "random" # "no_augmentation", "color_augmentation", "inpainting_augmentation", "standard", "random"
augmentation = [None,
                "horizontal_flip", 
                "vertical_flip", 
                "rotation", 
                "transpose", 
                "elastic_transformation", 
                "grid_distortion", 
                "optical_distortion",
                #"color_transfer", 
                #"inpainting"]
]

dataset_dir = getDatasetPath()

batch_size = 3
patch_size = (640, 640)
color_model = "RGB"

dataloaders = create_dataloader(tile_size="{}x{}".format(patch_size[0], patch_size[1]),
                                batch_size=batch_size, 
                                shuffle=True,
                                img_input_size=patch_size,
                                img_output_size=patch_size,
                                dataset_dir=dataset_dir,
                                color_model=color_model,
                                augmentation_strategy=augmentation_strategy,
                                start_epoch=1,
                                validation_split=0.2)

dataset_train_size = len(dataloaders['train'].dataset)
dataset_test_size = len(dataloaders['test'].dataset)




# %%
train_model_with_validation(dataloaders=dataloaders,
                            model=model,
                            n_epochs=n_epochs,
                            start_epoch=start_epoch,
                            batch_size=batch_size,
                            use_cuda=True,
                            augmentation_strategy=augmentation_strategy,
                            output_dir=model_dir,
                            augmentation_operations=augmentation,
                            result_file_csv=result_file_csv)


# %% [markdown]
# ### Plot loss and accuracy lines

# %%
import pandas as pd 
from IPython.core.display import HTML

training_dir = getDatasetTrainPath()
csv_file_path = "{}\\jaw_training_accuracy_loss.csv".format(training_dir)
df = pd.read_csv(csv_file_path) 

train = df[df['phase'] == 'train']
valid = df[df['phase'] == 'test']

#train_best_accuracy = train[train['accuracy']==train['accuracy'].max()]
#display(HTML(train_best_accuracy.to_html()))

#valid_best_accuracy = valid[valid['accuracy']==valid['accuracy'].max()]
#display(HTML(valid_best_accuracy.to_html()))

df_loss_lines = pd.DataFrame({
    'loss train (random)': train['loss'].to_numpy(),
    'loss valid (random)': valid['loss'].to_numpy()},
    index = train['epoch'])

df_accuracy_lines = pd.DataFrame({
    'acc train (random)': train['accuracy'].to_numpy(),
    'acc valid (random)': valid['accuracy'].to_numpy()}, 
    index = train['epoch'])



# %%
df_accuracy_lines

# %%
accuracy_lines = df_accuracy_lines.plot.line()

# %%
loss_lines = df_loss_lines.plot.line()

# %%
df_accuracy_lines['acc train (random)']=df_accuracy_lines['acc train (random)'].astype(float)
df_accuracy_lines['acc valid (random)']=df_accuracy_lines['acc valid (random)'].astype(float)
accuracy_lines = df_accuracy_lines.plot.line(title='Accuracy Train')

# %%
df_loss_lines['loss train (random)']=df_loss_lines['loss train (random)'].astype(float)
df_loss_lines['loss valid (random)']=df_loss_lines['loss valid (random)'].astype(float)
loss_lines = df_loss_lines.plot.line(title='Loss train')


