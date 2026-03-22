import numpy as np
import PIL.Image
# import matplotlib.pyplot as plt
import tensorflow as tf
import cv2
import os

from tensorflow.keras.applications.vgg19 import VGG19, preprocess_input

def tensor_to_image(tensor):
    tensor = tensor*255
    tensor = np.array(tensor, dtype=np.uint8)
    if np.ndim(tensor)>3:
        assert tensor.shape[0] == 1
        tensor = tensor[0]
    # PIL.Image.fromarray(tensor).save("output/output_{}.png".format(count))
    return PIL.Image.fromarray(tensor)

def load_image(path_to_img):
    max_dim = 512
    img = tf.io.read_file(path_to_img)
    img = tf.image.decode_image(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)

    shape = tf.cast(tf.shape(img)[:-1], tf.float32)
    long_dim = max(shape)
    scale = max_dim / long_dim

    new_shape = tf.cast(shape * scale, tf.int32)

    img = tf.image.resize(img, new_shape)
    img = img[tf.newaxis, :]
    return img, new_shape

def vgg_layers(layer_names):
    """ Creates a VGG model that returns a list of intermediate output values."""
    # Load our model. Load pretrained VGG, trained on ImageNet data
    vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet')
    vgg.trainable = False

    outputs = [vgg.get_layer(name).output for name in layer_names]

    model = tf.keras.Model([vgg.input], outputs)
    return model

def gram_matrix(input_tensor):
    result = tf.linalg.einsum('bijc,bijd->bcd', input_tensor, input_tensor)
    input_shape = tf.shape(input_tensor)
    num_locations = tf.cast(input_shape[1]*input_shape[2], tf.float32)
    return result/(num_locations)

def clip_0_1(image):
    return tf.clip_by_value(image, clip_value_min=0.0, clip_value_max=1.0)


def get_frames_from_video(path):
    frames = []
    count = 0
    source = cv2.VideoCapture(path)

    fps = source.get(cv2.CAP_PROP_FPS)   # Frames per second

    while 1:
        ret, frame = source.read()
        if not ret:
            break
        if count < 3:
            path = 'video_frames/frame_{}.png'.format(str(count))
            cv2.imwrite(path,frame)

            frame_img, new_shape = load_image(path)

            frame_height,frame_width = new_shape
            
            frames.append(frame_img)
        else:
            break
        count += 1
        
    source.release()
    
    return frames, frame_height,frame_width,fps

def get_video_from_frames(frames,frame_height,frame_width,fps):
    out = cv2.VideoWriter('output.mp4', cv2.VideoWriter_fourcc(*'mp4v') , fps, (frame_width, frame_height))
    img_array = []
    count = 0
    if not os.path.isdir('frames'):
        os.makedirs('frames')
    
    for frame in frames:
        path = 'frames/frame_{}.png'.format(str(count))
        # cv2.imwrite(path,tensor_to_image(frame))
        tensor_to_image(frame).save(path)

        img = cv2.imread(path)
        img_array.append(img)

        count += 1

    for frame in img_array:
        out.write(frame)
    out.release()
    return

def save_images(frames):
    count = 0
    for frame in frames:
        path = 'output/images/frame_{}.png'.format(str(count))
        cv2.imwrite(path,frame)
        count += 1

def save_image(frame,count):
    path = 'output/frames/frame_{}.png'.format(str(count))
    tensor_to_image(frame).save(path)
    # cv2.imwrite(path,frame)

def check_4D(frame):
    if frame.ndim != 4:
        frame = frame[np.newaxis,...]
        
    return frame

def convert_to_np(image1,image2):
    
    if type(image1) != np.ndarray:
        image1 = image1.numpy()
    if type(image2) != np.ndarray:
        image2 = image2.numpy()

    if image1.ndim == 4:
        image1 = np.squeeze(image1,axis=0)
    if image2.ndim == 4:
        image2 = np.squeeze(image2,axis=0)

    return image1,image2

# def high_pass_x_y(image):
#     x_var = image[:, :, 1:, :] - image[:, :, :-1, :]
#     y_var = image[:, 1:, :, :] - image[:, :-1, :, :]

#     return x_var, y_var

# def total_variation_loss(image):
#     x_deltas, y_deltas = high_pass_x_y(image)
#     return tf.reduce_sum(tf.abs(x_deltas)) + tf.reduce_sum(tf.abs(y_deltas))