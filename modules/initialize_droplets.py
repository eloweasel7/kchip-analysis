import matplotlib.pyplot as plt
from skimage.feature import blob_dog
import quilt as quilt
import pandas as pd
from scipy.ndimage.filters import convolve
import numpy as np
import multiprocessing as mp
from pathos.multiprocessing import ProcessingPool as Pool
import cv2

import sys
sys.path.insert(1, '../../kchipModules/')
import kchip_v4.io as kchip_io

config_glo = 0
wells_glo = 0




def initialize_droplets(wells, config):
    """ Find droplet positions and dye intensities from well locations.
    Args:
        wells (DataFrame): all wells in kchip.
        folder_path (String): path to folder with premerge images.
    Returns:
        droplets_df (DataFrame): droplet positions, frame indices, and dye values.
    """
    droplets_df = pd.DataFrame(columns = ['ImageX','ImageY','Radius','Well_ID','IndexX','IndexY'])
    folder_path = config['image']['base_path']

    for x in range(1,np.max(wells['IndexX'].to_numpy())+1):
        for y in range(1,np.max(wells['IndexY'].to_numpy())+1):
            frame_wells = wells.query('IndexX == @x and IndexY == @y')
            cropped_well_images = quilt.crop_to_well(frame_wells,f'{folder_path}/Ab-PS-1_HKB1_premerge_{x}_{y}.tif')

            img = kchip_io.read(config,x,y,t='premerge')
            fig,ax = plt.subplots()
            ax.set_title(f'{x}, {y}')
            ax.imshow(img)
            dyes = local_average(img[:,:,config['image']['dyes']])
            print('dimensions:', dyes.shape)

            print(f'{frame_wells.shape} well locations found, {len(cropped_well_images)} images found')
            frame_wells['Image'] = cropped_well_images
            droplets = detect_blobs(frame_wells)
            droplets_ = pd.DataFrame(droplets, columns = ['ImageX','ImageY','Radius','Well_ID','IndexX','IndexY'])
            to_add = pd.DataFrame(dyes[droplets_['ImageY'],droplets_['ImageX']])
            droplets_[['Dye '+str(d) for d in range(to_add.shape[-1])]]= to_add
            droplets_df = pd.concat([droplets_df, droplets_])

    droplets_df['Hash'] = droplets_df.apply(lambda row: hash((row['IndexX'],row['IndexY'],row['Well_ID'])),axis=1)


    return droplets_df


def initialize_droplets_pools(wells, config):
    """
    Find droplet positions and dye intensities for every kchip frame in parallel.
    Args:
        wells (DataFrame): all wells in kchip, with IndexX and IndexY frame indices.
        config (dict): config settings.
    Returns:
        postwells_df_all (DataFrame): droplet positions, radii, well IDs, frame indices,
        dye values, and hashes for all frames.
    """
    global config_glo
    config_glo = config
    global wells_glo
    wells_glo = wells

    # make list of wells
    indices = [(x,y) for x in range(1, np.max(wells['IndexX'].to_numpy())+1) for y in range(1, np.max(wells['IndexY'].to_numpy())+1)]

    print(indices)

    # create the multiprocessing pool
    cores = mp.cpu_count()//int(1)
    pool = Pool(cores)
    print('pools initiated')
    # process the dataFrame by mapping function to each df across the pool
    droplets_list = pool.map(initialize_droplets_by_frame,indices)

    # close down the pool and join
    pool.close()
    pool.join()
    pool.clear()

    postwells_df_all = pd.concat(droplets_list)
    return postwells_df_all



def initialize_droplets_by_frame(xy):
    """ Find droplet positions and dye intensities from well locations.
    Args:
        wells (DataFrame): all wells in kchip.
        folder_path (String): path to folder with premerge images.
    Returns:
        droplets_df (DataFrame): droplet positions, frame indices, and dye values.
    """
    droplets = []
    folder_path = config_glo['image']['base_path']

    x, y = xy[0], xy[1]

    frame_wells = wells_glo.query('IndexX == @x and IndexY == @y')
    cropped_well_images = quilt.crop_to_well(frame_wells,f'{folder_path}/Ab-PS-1_HKB1_premerge_{x}_{y}.tif')

    img = kchip_io.read(config_glo,x,y,t='premerge')
    dyes = local_average(img[:,:,config_glo['image']['dyes']])

    print(f'{frame_wells.shape} well locations found, {len(cropped_well_images)} images found')
    frame_wells['Image'] = cropped_well_images
    droplets += detect_blobs(frame_wells)
    droplets_df = pd.DataFrame(droplets, columns = ['ImageX','ImageY','Radius','Well_ID','IndexX','IndexY'])
    to_add = pd.DataFrame(dyes[droplets_df['ImageY'],droplets_df['ImageX']])
    droplets_df[['Dye '+str(d) for d in range(to_add.shape[-1])]]= to_add

    droplets_df['Hash'] = droplets_df.apply(lambda row: hash((row['IndexX'],row['IndexY'],row['Well_ID'])),axis=1)

    return droplets_df


def detect_blobs(wells):
    """ Locate droplets within wells, and discard wells that have more or less than two droplets.
    Args:
        wells (DataFrame): wells within one kchip image frame.
    Returns:
        droplets (list): droplet positions in context of kchip iamge frame.
    """
    droplets = []

    for well in wells.itertuples():
        blobs = blob_dog(well.Image, max_sigma=15, min_sigma = 3, threshold=0.01, overlap = .3, exclude_border = (int(well.Width*.1), int(well.Height*.1)))
        blobs[:, 2] = blobs[:, 2] * 2
        positional_blobs = [[int(well.X-well.Width*0.2+blob[1]), int(well.Y-well.Height*0.2+blob[0]), int(blob[2]), well.Well_ID, well.IndexX, well.IndexY] for blob in blobs]
        if len(positional_blobs) == 2:
            if abs(positional_blobs[0][0]-positional_blobs[1][0]) < well.Width/7:
                droplets += positional_blobs
            # if(size_one/size_two > 0.7 and size_one/size_two < 1.43):
            #     droplets += positional_blobs
    return droplets


def local_average(image,filter_size=5,show=0):
    """ Compute local averages by convolution for droplet color estimation.
    Args:
        image (2/3-d array, uint16): kchip frame.
        filter_size (odd integer): the size of the window to use.
    Returns:
        filtered_image (2/3-d array, same size as input): convolved image.
    """
    f = 1./filter_size**2*np.ones((filter_size,filter_size))

    if len(image.shape) == 3:
        maxSlice = image.shape[2]
    else:
        maxSlice = 1

    filtered_image = np.zeros(image.shape)
    for iSlice in range(maxSlice):
        filtered_image[:,:,iSlice] = convolve(image[:,:,iSlice],f)

    return filtered_image


def average_size(df):
    """ Compute average size of droplets across entire kchip and replace all droplet
    radii with this value.
    Arguments:
        df (DataFrame): the droplets DataFrame
    """
    avg_size = np.mean(df['Radius'])
    df['Radius'] = avg_size
