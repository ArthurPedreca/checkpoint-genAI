import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# =====================
# Script de treinamento do VAE no PneumoniaMNIST
# =====================

# Hiperparametros
LATENT_DIM = 16
BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 1e-3

# Diretorios
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
WEIGHTS_PATH = os.path.join(MODELS_DIR, 'vae_pneumonia.weights.h5')
CONFIG_PATH = os.path.join(MODELS_DIR, 'config.json')
RECON_FIG_PATH = os.path.join(OUTPUTS_DIR, 'reconstructions.png')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

np.random.seed(42)
tf.random.set_seed(42)

try:
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
except Exception:
    pass


def load_pneumonia_mnist(split: str):
    from medmnist import PneumoniaMNIST
    dataset = PneumoniaMNIST(split=split, download=True)
    images = dataset.imgs.astype('float32')
    if images.max() > 1.0:
        images = images / 255.0
    if images.ndim == 3:
        images = np.expand_dims(images, axis=-1)
    return images


def create_tf_dataset(images, batch_size, training):
    ds = tf.data.Dataset.from_tensor_slices(images)
    if training:
        ds = ds.shuffle(buffer_size=min(len(images), 10000), seed=42)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


class Sampling(tf.keras.layers.Layer):
    def call(self, inputs, **kwargs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


def build_encoder(latent_dim):
    inputs = tf.keras.Input(shape=(28, 28, 1))
    x = tf.keras.layers.Conv2D(32, 3, strides=2, padding='same', activation='relu')(inputs)
    x = tf.keras.layers.Conv2D(64, 3, strides=2, padding='same', activation='relu')(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    z_mean = tf.keras.layers.Dense(latent_dim, name='z_mean')(x)
    z_log_var = tf.keras.layers.Dense(latent_dim, name='z_log_var')(x)
    z = Sampling()([z_mean, z_log_var])
    return tf.keras.Model(inputs, [z_mean, z_log_var, z], name='encoder')


def build_decoder(latent_dim):
    latent_inputs = tf.keras.Input(shape=(latent_dim,))
    x = tf.keras.layers.Dense(7 * 7 * 64, activation='relu')(latent_inputs)
    x = tf.keras.layers.Reshape((7, 7, 64))(x)
    x = tf.keras.layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')(x)
    x = tf.keras.layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')(x)
    outputs = tf.keras.layers.Conv2DTranspose(1, 3, padding='same', activation='sigmoid')(x)
    return tf.keras.Model(latent_inputs, outputs, name='decoder')


class VAE(tf.keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = tf.keras.metrics.Mean(name='loss')
        self.recon_loss_tracker = tf.keras.metrics.Mean(name='reconstruction_loss')
        self.kl_loss_tracker = tf.keras.metrics.Mean(name='kl_loss')

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

    def call(self, inputs, training=False):
        z_mean, z_log_var, z = self.encoder(inputs, training=training)
        return self.decoder(z, training=training)

    def compute_losses(self, data, reconstruction, z_mean, z_log_var):
        bce = tf.keras.losses.binary_crossentropy(data, reconstruction)
        axes = tf.range(1, tf.rank(bce))
        recon_loss = tf.reduce_mean(tf.reduce_sum(bce, axis=axes))
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )
        return recon_loss + kl_loss, recon_loss, kl_loss

    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data, training=True)
            reconstruction = self.decoder(z, training=True)
            total_loss, recon_loss, kl_loss = self.compute_losses(data, reconstruction, z_mean, z_log_var)
        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        z_mean, z_log_var, z = self.encoder(data, training=False)
        reconstruction = self.decoder(z, training=False)
        total_loss, recon_loss, kl_loss = self.compute_losses(data, reconstruction, z_mean, z_log_var)
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}


def visualize_reconstructions(model, images, save_path, num_examples=8):
    num_examples = min(num_examples, images.shape[0])
    batch = images[:num_examples]
    recons = model.predict(batch, verbose=0)
    plt.figure(figsize=(2 * num_examples, 4))
    for i in range(num_examples):
        plt.subplot(2, num_examples, i + 1)
        plt.imshow(batch[i].squeeze(), cmap='gray')
        plt.axis('off')
        if i == 0:
            plt.title('Original')
        plt.subplot(2, num_examples, num_examples + i + 1)
        plt.imshow(recons[i].squeeze(), cmap='gray')
        plt.axis('off')
        if i == 0:
            plt.title('Reconstruida')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def main():
    print('Carregando PneumoniaMNIST...')
    x_train = load_pneumonia_mnist('train')
    x_val = load_pneumonia_mnist('val')
    print(f"Treino: {x_train.shape}, Validacao: {x_val.shape}")

    ds_train = create_tf_dataset(x_train, BATCH_SIZE, training=True)
    ds_val = create_tf_dataset(x_val, BATCH_SIZE, training=False)

    encoder = build_encoder(LATENT_DIM)
    decoder = build_decoder(LATENT_DIM)
    vae = VAE(encoder, decoder)
    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE))
    _ = vae(tf.zeros((1, 28, 28, 1)), training=False)

    print('Iniciando treinamento...')
    vae.fit(ds_train, validation_data=ds_val, epochs=EPOCHS, verbose=2)

    print(f'Salvando pesos em: {WEIGHTS_PATH}')
    vae.save_weights(WEIGHTS_PATH)
    with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
        json.dump({'latent_dim': LATENT_DIM}, f, ensure_ascii=False, indent=2)

    print(f'Gerando figura de reconstrucoes em: {RECON_FIG_PATH}')
    visualize_reconstructions(vae, x_val, save_path=RECON_FIG_PATH, num_examples=8)
    print('Concluido.')


if __name__ == '__main__':
    main()
