import datetime
import os
import sys
import time
import csv

import torch.optim as optim
from torch.autograd import Variable

current_path = os.path.abspath('.')
root_path = os.path.dirname(os.path.dirname(current_path))
sys.path.append(root_path)

from sourcecode.MANDIBULA.bones_dataloader import *
from sourcecode.unet_model import *

import torch

def soft_dice_loss(probs: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    target = (target > 0.5).float()
    dims = (1, 2, 3)
    intersection = (probs * target).sum(dim=dims)
    denom = probs.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return 1.0 - dice.mean()

def dice_coeff_from_probs(probs: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> float:
    """
    probs: (B, 1, H, W) com valores em [0,1] (saída com sigmoid)
    target: (B, 1, H, W) binário {0,1} (ou {0,255} será binarizado)
    """
    # garante float e binário
    target = (target > 0.5).float()
    preds = (probs >= threshold).float()

    # soma por imagem e faz média no batch
    dims = (1, 2, 3)
    intersection = (preds * target).sum(dim=dims)
    denom = preds.sum(dim=dims) + target.sum(dim=dims)

    dice = (2.0 * intersection + eps) / (denom + eps)
    return float(dice.mean().item())

def should_early_stop(
    current_epoch: int,
    current_metric: float,
    best_metric: float,
    epochs_without_improve: int,
    patience: int = 7,
    min_delta: float = 1e-4,
    warmup_epochs: int = 5,
):
    """
    Early stopping por métrica (maior é melhor), com warmup.

    - Durante warmup: atualiza best_metric se melhorar, mas nunca para e não conta "sem melhora".
    - Após warmup: aplica patience normalmente.
    """

    # Sempre atualiza best se houver melhoria (mesmo no warmup)
    improved = current_metric > (best_metric + min_delta)
    if improved:
        best_metric = current_metric
        epochs_without_improve = 0
    else:
        # Só conta "sem melhora" depois do warmup
        if current_epoch >= warmup_epochs:
            epochs_without_improve += 1

    # Só permite parar depois do warmup
    stop = (current_epoch >= warmup_epochs) and (epochs_without_improve >= patience)

    return stop, best_metric, epochs_without_improve

def train_model_with_validation(dataloaders,
                                model=None,
                                patch_size=(640, 640),
                                n_epochs=1,
                                start_epoch=1,
                                batch_size=1,
                                use_cuda=False,
                                output_dir="../../models",
                                augmentation_strategy="random",
                                augmentation_operations=[None],
                                result_file_csv="../../datasets/ORCA/training/orca_training_accuracy_loss.csv"):

    # Checking for GPU availability
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if use_cuda else "cpu"
    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")
    logger.info('Runing on: {} | GPU available? {}'.format(device, torch.cuda.is_available()))

    torch.backends.cudnn.benchmark = True
    torch.cuda.empty_cache()
    
    if model is None:
        model = UNet(in_channels=3, out_channels=1, padding=True, img_input_size=patch_size).to(device)
    else:
        model = model.to(device)

    augmentation = augmentation_strategy if augmentation_strategy in ["no_augmentation", "color_augmentation", "inpainting_augmentation"] else "{}_{}_operations".format(augmentation_strategy, len(augmentation_operations)-1)
    with open(result_file_csv, mode='a+') as csv_file:
        csv_writer = csv.writer(csv_file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
        csv_writer.writerow(['model', 'augmentation', 'phase', 'epoch', 'loss', 'accuracy', 'dice', 'date', 'transformations'])

    criterion = nn.BCELoss().to(device)
    optimizer = optim.Adam(model.parameters())
    optimizer.zero_grad(set_to_none=True)

    best_loss = 1.0
    best_acc = 0.0
    best_dice = 0.0
    best_dice_es = 0.0
    epochs_without_improve = 0
    patience = 12
    best_model_path = None

    since = time.time()
    qtd_images = 0
    for epoch in range(start_epoch, n_epochs + 1):

        time_elapsed = time.time() - since

        if epoch == start_epoch: 
            filename = ""
        
        logger.info("")
        logger.info("-" * 20)
        logger.info('Epoch {}/{} {} ({:.0f}m {:.0f}s) {}'.format(epoch, n_epochs, augmentation, time_elapsed // 60,
                                                                 time_elapsed % 60,
                                                                 datetime.datetime.now()))
        logger.info("-" * 20)

        epoch_loss = {}
        epoch_acc = {}
        epoch_dice = {}
        #phases = ['train', 'test']
        phases = ['train', 'valid']

        for phase in phases:

            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()  # Set model to evaluate mode
            
            running_loss = 0.0
            running_accuracy = 0.0
            running_dice = 0.0

            for batch_idx, (data, target, fname, original_size) in enumerate(dataloaders[phase]):

                if batch_idx % 200 == 0:
                    logger.info(f"[{phase}] batch {batch_idx}/{len(dataloaders[phase])} fname: {fname[0]}")

                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True).unsqueeze(1)

                optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(phase == 'train'):

                    output = model(data)

                    target_bin = (target > 0.5)
                    loss = 0.5 * criterion(output, target) + 0.5 * soft_dice_loss(output, target)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                    preds = (output >= 0.5)
                    acc = (preds == target_bin).float().mean().item()
                    dice = dice_coeff_from_probs(output, target, threshold=0.5)  # já binariza internamente
                    
                    running_loss += loss.item() * data.size(0)
                    running_accuracy += acc
                    running_dice += dice

                    qtd_images = (batch_idx + 1) * len(data) if phase == 'train' else qtd_images

            num_batches = len(dataloaders[phase])
            epoch_loss[phase] = running_loss / len(dataloaders[phase].dataset)
            epoch_acc[phase] = running_accuracy / num_batches
            epoch_dice[phase] = running_dice / num_batches

        monitor = 'valid' if 'valid' in epoch_loss else 'train'
        if (
            epoch == start_epoch
            or epoch_dice[monitor] > best_dice
        ):
            filename = save_model(output_dir, model, patch_size, epoch, qtd_images , batch_size, augmentation_strategy, optimizer, loss)
            best_model_path = os.path.join(output_dir, filename)
            logger.info(f"[BEST] epoch={epoch} best_dice={best_dice:.6f} saved={filename}")

        if epoch_loss[monitor] < best_loss:
            best_loss = epoch_loss[monitor]
        if epoch_acc[monitor] > best_acc:
            best_acc = epoch_acc[monitor]
        if epoch_dice[monitor] > best_dice:
            best_dice = epoch_dice[monitor]

        logger.info("-" * 20)


        with open(result_file_csv, mode='a+') as csv_file:
            csv_writer = csv.writer(csv_file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
            for phase in phases:
                csv_writer.writerow([filename, augmentation, phase, epoch, epoch_loss[phase], epoch_acc[phase], epoch_dice[phase], datetime.datetime.now(), str(augmentation_operations).replace(",", "")])

        current_epoch = epoch - start_epoch
        stop, best_dice_es, epochs_without_improve = should_early_stop(
            current_epoch=current_epoch,
            current_metric=epoch_dice['valid'],
            best_metric=best_dice_es,
            epochs_without_improve=epochs_without_improve,
            patience=patience,
            min_delta=0.001
        )

        if stop:
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break

    time_elapsed = time.time() - since
    logger.info('-' * 20)
    logger.info('{:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    logger.info('Best accuracy: {}'.format(best_acc))
    logger.info('Best dice: {}'.format(best_dice))
    logger.info('Best loss: {}'.format(best_loss))

    save_model(output_dir, model, patch_size, epoch, qtd_images, batch_size, augmentation_strategy, optimizer, loss)

    if best_model_path is not None and "valid" in dataloaders:
        ckpt = torch.load(best_model_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)

        thresholds = [round(float(t), 2) for t in torch.arange(0.1, 0.91, 0.05)]
        best_thr, best_dice_thr, dice_by_thr = find_best_threshold_on_valid(
            model=model,
            dataloader_valid=dataloaders["valid"],
            device=device,
            thresholds=thresholds
        )

        logger.info(f"[THRESH SWEEP] best_thr={best_thr} best_valid_dice={best_dice_thr:.6f}")
        logger.info(f"[THRESH SWEEP] dice@0.50={dice_by_thr.get(0.5, float('nan')):.6f}")
    else:
        logger.warning("Não foi possível rodar threshold sweep (sem best_model_path ou sem valid).")


def save_model(model_dir, model, patch_size, epoch, imgs, batch_size, augmentation_strategy, optimizer, loss):
    """
    Save the trained model
    """
    filename = 'JAW__Size-{}x{}_Epoch-{}_Images-{}_Batch-{}__{}.pth'.format(patch_size[0], patch_size[1], epoch, imgs, batch_size, augmentation_strategy)
    logger.info("Saving the model: '{}'".format(filename))

    filepath = os.path.join(model_dir, filename) if model_dir is not None else filename
    with open(filepath, 'wb') as f:
        torch.save({
            'epoch': epoch,
            'batch_size': batch_size,
            'dataset': 'JAWDataset',
            'model_in_channels': model.model_input_channels(),
            'model_out_channels': model.model_output_channels(),
            'model_up_mode': model.model_up_mode(),
            'model_padding': model.model_padding(),
            'criterion': 'nn.BCELoss',
            'optimizer': 'optim.Adam',
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss
        }, f)
    return filename

import torch

@torch.no_grad()
def find_best_threshold_on_valid(model, dataloader_valid, device, thresholds=None, eps=1e-7):
    """
    Retorna: best_thr, best_dice, dice_by_thr(dict)
    Assume saída do modelo já é probabilidade em [0,1] (sigmoid).
    """
    if thresholds is None:
        thresholds = [round(float(t), 2) for t in torch.arange(0.1, 0.91, 0.05)]

    model.eval()

    dice_sum = {t: 0.0 for t in thresholds}
    n_samples = 0

    for data, target, fname, original_size in dataloader_valid:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True).unsqueeze(1)
        target = (target > 0.5).float()  # binariza 0/255

        probs = model(data)  # (B,1,H,W) em [0,1]
        bs = data.size(0)
        n_samples += bs

        # calcula Dice por threshold, ponderando pelo batch size
        dims = (1, 2, 3)
        for t in thresholds:
            preds = (probs >= t).float()
            intersection = (preds * target).sum(dim=dims)
            denom = preds.sum(dim=dims) + target.sum(dim=dims)
            dice = ((2.0 * intersection + eps) / (denom + eps)).mean().item()
            dice_sum[t] += dice * bs

    dice_by_thr = {t: (dice_sum[t] / max(n_samples, 1)) for t in thresholds}
    best_thr = max(dice_by_thr, key=dice_by_thr.get)
    best_dice = dice_by_thr[best_thr]
    return best_thr, best_dice, dice_by_thr

if __name__ == '__main__':

    dataset_dir = "../../datasets/ORCA"
    model_dir = "../../models"
    
    augmentation_strategy = "random" # "no_augmentation", "color_augmentation", "inpainting_augmentation", "standard", "random"
    augmentation = [None,
                    "horizontal_flip", 
                    "vertical_flip", 
                    "rotation", 
                    "transpose", 
                    "elastic_transformation", 
                    "grid_distortion", 
                    "optical_distortion", 
                    "color_transfer", 
                    "inpainting"]
    #[None, "horizontal_flip", "vertical_flip", "rotation", "transpose", "elastic_transformation", "grid_distortion", "optical_distortion", "color_transfer", "inpainting"]

    start_epoch = 1
    batch_size = 1
    patch_size = (640, 640)
    color_model = "LAB"
    dataloaders = create_dataloader(tile_size="{}x{}".format(patch_size[0], patch_size[1]),
                                    batch_size=batch_size,
                                    shuffle=False,
                                    img_input_size=patch_size,
                                    img_output_size=patch_size,
                                    dataset_dir=dataset_dir,
                                    color_model=color_model,
                                    augmentation=augmentation,
                                    augmentation_strategy=augmentation_strategy,
                                    start_epoch=start_epoch,
                                    validation_split=0.0)

    # loads our u-net based model to continue previous training
    #trained_model_version = "ORCA__Size-640x640_Epoch-10_Images-4181_Batch-1__random_distortion"
    #trained_model_path = "{}/{}.pth".format(model_dir, trained_model_version)
    #model = load_checkpoint(file_path=trained_model_path, img_input_size=patch_size, use_cuda=True)

    # starts the training from scratch
    model = None

    # train the model
    result_file_csv = "../../datasets/ORCA/training/orca_training_accuracy_loss.csv"
    train_model_with_validation(dataloaders=dataloaders,
                                model=model,
                                n_epochs=100,
                                start_epoch=start_epoch,
                                augmentation_strategy=augmentation_strategy,
                                output_dir=model_dir,
                                augmentation_operations=augmentation,
                                result_file_csv=result_file_csv)
