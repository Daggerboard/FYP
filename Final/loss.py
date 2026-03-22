import tensorflow as tf

def style_content_loss(outputs, omega, c, index, image, num_content_layers,num_style_layers, style_targets, content_targets, J, use_temporal):
    style_weight=1e-2
    content_weight=1e4
    temporal_weight = 3e7

    style_outputs = outputs['style']
    content_outputs = outputs['content']
    style_loss = tf.add_n([tf.reduce_mean((style_outputs[name]-style_targets[name])**2) 
                           for name in style_outputs.keys()])
    style_loss *= style_weight / num_style_layers

    content_loss = tf.add_n([tf.reduce_mean((content_outputs[name]-content_targets[name])**2) 
                             for name in content_outputs.keys()])
    content_loss *= content_weight / num_content_layers

    loss = style_loss + content_loss

    if use_temporal:
        temporal_loss = 0
        if index > 0:
            for i in J:
                if index - i < 0:
                    break
                temporal_loss += tf.add_n([tf.reduce_mean(((image - omega[i]) * c[i]) ** 2)])
            temporal_loss *= temporal_weight
        loss += temporal_loss

    return loss