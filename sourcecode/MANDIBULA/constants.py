dataset = "JAW"
phase_test = "testing"
phase_train = "training"

def getDatasetPath():
    return f'D:\\Igor\\datasets\\{dataset}'

def getDatasetTrainPath():
    return f'{getDatasetPath()}\\{phase_train}'

## RAW
def getRawTiffTestPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_test}\\'
    return f'{base_path}wsi\\tiff\\'

def getRawTiffTrainPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_train}\\'
    return f'{base_path}wsi\\tiff\\'

def getRawPngTestPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_test}\\'
    return f'{base_path}wsi\\png\\'

def getRawPngTrainPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_train}\\'
    return f'{base_path}wsi\\png\\'

## LABEL
def getLabelTiffTestPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_test}\\'
    return f'{base_path}labelled_images\\tiff\\'

def getLabelTiffTrainPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_train}\\'
    return f'{base_path}labelled_images\\tiff\\'

def getLabelPngTestPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_test}\\'
    return f'{base_path}labelled_images\\png\\'

def getLabelPngTrainPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_train}\\'
    return f'{base_path}labelled_images\\png\\'

## MASK
def getMaskPngTestPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_test}\\'
    return f'{base_path}annotations\\png\\'

def getMaskPngTrainPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_train}\\'
    return f'{base_path}annotations\\png\\'

def getMaskTiffTestPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_test}\\'
    return f'{base_path}annotations\\tiff\\'

def getMaskTiffTrainPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_train}\\'
    return f'{base_path}annotations\\tiff\\'

def getBasePatchesTestPath():
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_test}\\'
    return f'{base_path}wsi\\patch\\640x640\\'

def getOriginalPatchesTestPath(img_name):
    base_path = f'D:\\Igor\\datasets\\{dataset}\\{phase_test}\\'
    return f'{base_path}wsi\\patch\\640x640\\{img_name}\\01-roi\\01-original\\'

def getOutputPatchesTestPath(img_name):
    return f'D:\\Igor\\datasets\\{dataset}\\results\\JAW__Size-640x640_Epoch-17_Images-4631_Batch-3__random\\testing\\wsi\\patch\\640x640\\{img_name}\\'