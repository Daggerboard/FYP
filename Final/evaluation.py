import os
import numpy as np
import tensorflow as tf
import utils
import cv2

from lpips.models.lpips_tensorflow import learned_perceptual_metric_model


# def load_image(fn):
#     image = Image.open(fn)
#     size = image.size
#     image = np.asarray(image)
#     image = np.expand_dims(image, axis=0)

#     image = tf.constant(image, dtype=tf.dtypes.float32)
#     return image, size

def calculate_lpips(image1,image2):
    image1 = image1 * 255
    image2 = image2 * 255
    image1 = utils.check_4D(image1.numpy())
    image2 = utils.check_4D(image2.numpy())

    image_size = None
    model_dir = './lpips/models'
    vgg_ckpt_fn = os.path.join(model_dir, 'vgg', 'vgg.weights.h5')
    lin_ckpt_fn = os.path.join(model_dir, 'lin', 'lin.weights.h5')

    lpips = learned_perceptual_metric_model(image_size, vgg_ckpt_fn, lin_ckpt_fn)

    dist01 = lpips([image1, image2])
    return round(dist01[0].numpy(),3)

def calculate_psnr(image1,image2):
    return tf.image.psnr(image1,image2,max_val=1.0)

def calculate_ssim(image1,image2):
    return tf.image.ssim(image1,image2,max_val=1.0, filter_size=11, filter_sigma=1.5, k1=0.01, k2=0.03)

