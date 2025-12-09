use glob::glob;
use image::{ImageReader, load_from_memory};
use image::imageops::FilterType;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use burn::backend::ndarray::{NdArray, NdArrayDevice};
use burn::backend::Autodiff;
use burn::data::dataloader::batcher::Batcher;
use burn::data::dataloader::DataLoaderBuilder;
use burn::data::dataset::Dataset;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{loss::CrossEntropyLoss, Linear, LinearConfig, Relu};
use burn::optim::{Adam, AdamConfig, GradientsParams, Optimizer};
use burn::prelude::ElementConversion;
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData};

pub type B = Autodiff<NdArray>;

/* ---------------------------- Load image ---------------------------- */
fn load_image_to_tensor(path: &Path, size: u32) -> Tensor<B, 4> {
    let img = ImageReader::open(path).unwrap().decode().unwrap();
    let img = img.resize_exact(size, size, image::imageops::Nearest); //mengambil piksel terdekat
    let img = img.to_rgb8();

    let mut data = Vec::with_capacity((size * size * 3) as usize);
    for px in img.pixels() {
        data.push(px[0] as f32 / 255.0);
        data.push(px[1] as f32 / 255.0);
        data.push(px[2] as f32 / 255.0);
    }

    Tensor::from_data(
        TensorData::new(data, [1, 3, size as usize, size as usize]),
        &NdArrayDevice::default(),
    )
}

/* ---------------------------- Dataset ---------------------------- */
#[derive(Debug, Clone)]
pub struct ImageDataset {
    items: Vec<(PathBuf, usize)>,
    img_size: u32,
}

impl ImageDataset {
    pub fn new(folder: &str, size: u32, classes: &[&str]) -> Self {
        let mut items = vec![];

        for (idx, class) in classes.iter().enumerate() {
            for entry in glob(&format!("{}/{}/**/*.*", folder, class))//sesuai dengan path 
                .unwrap()
                .flatten()
            {
                if let Some(ext) = entry.extension().and_then(|e| e.to_str()) {
                    if ["jpg", "jpeg", "png"].contains(&ext.to_lowercase().as_str()) {
                        items.push((entry.to_path_buf(), idx));
                    }
                }
            }
        }

        items.sort();
        Self {
            items,
            img_size: size,
        }
    }
}

impl Dataset<(Tensor<B, 4>, usize)> for ImageDataset {
    fn get(&self, index: usize) -> Option<(Tensor<B, 4>, usize)> {
        let (path, label) = self.items.get(index)?.clone();
        Some((load_image_to_tensor(&path, self.img_size), label))
    }
    fn len(&self) -> usize {
        self.items.len()
    }
}

/* ---------------------------- Batcher ---------------------------- */
/// Batch helper to create tensors [B, C, H, W] and label tensor [B,4]
#[derive(Clone)]
pub struct ImageBatcher<B: Backend> {
    device: B::Device,
}
impl<B: Backend>
    Batcher<B, (Tensor<B, 4>, usize), (Tensor<B, 4>, Tensor<B, 1, Int>)>
    for ImageBatcher<B>
{
    fn batch(
        &self,
        items: Vec<(Tensor<B, 4>, usize)>,
        device: &B::Device,
    ) -> (Tensor<B, 4>, Tensor<B, 1, Int>)
    {
        let mut images = Vec::with_capacity(items.len());
        let mut labels = Vec::with_capacity(items.len());

        for (img, lbl) in items {
            images.push(img);

            let lbl_tensor = Tensor::<B, 1, Int>::from_data(
                TensorData::new(vec![lbl as i64], [1]),
                device,
            ); // karena hanya klasfikasi kelas saja jadi 1 dimensi cukup
            labels.push(lbl_tensor);
        }

        (
            Tensor::cat(images, 0),
            Tensor::cat(labels, 0),
        )
    }
}



/* ---------------------------- CNN Model ---------------------------- */
#[derive(Module, Debug)]
pub struct SimpleCNN<B: Backend> {
    conv1: Conv2d<B>,
    conv2: Conv2d<B>, 
    conv3: Conv2d<B>, 
    conv4: Conv2d<B>, 
    fc: Linear<B>,
    relu: Relu,
    pool: MaxPool2d, 
}

impl<B: Backend> SimpleCNN<B> {
    pub fn new(device: &B::Device, num_classes: usize) -> Self {
        Self {
            conv1: Conv2dConfig::new([3, 8], [3, 3]).init(device), //in rgb = 3, diharapkan output konvolusi(feature map) = 8
            conv2: Conv2dConfig::new([8, 16], [3, 3]).init(device), //kernel akan digeser 3x3 
            conv3: Conv2dConfig::new([16, 32], [3, 3]).init(device), //kernel akan digeser 3x3 
            conv4: Conv2dConfig::new([32, 64], [3, 3]).init(device), //kernel akan digeser 3x3 
            fc: LinearConfig::new(64 * 51 * 51, num_classes).init(device), // jadi 51 karena input 224 -> conv1 :222 -> pool 111, conv2 -> 109 -> conv3 -> 107 -> Pool2 -> 53, conv4 -> 51
            relu: Relu::new(), //activation untuk mengubah hasil kalkulasi convolutional
            pool: MaxPool2dConfig::new([2, 2]).init(), //untuk mengurangi dimensi x dan y jadi setengah
        }
    }

    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        // Conv1: ekstract fitur (edge, garis) → Relu: membuat data lebih nonliear(data yang tidak tersusun secara berurutan) → Pool: mengecilkan dimensi, mengurangi noise, mempercepat output
        let x = self.pool.forward(self.relu.forward(self.conv1.forward(x)));

        // Conv2 → Relu tanpa pool karena disini akan belajar tekstur / pola kalau dipool nanti bisa terlalu kecil
        let x = self.relu.forward(self.conv2.forward(x));

        // Conv3 : channel besar → Relu → Pool untuk mengurangi size dan resiko overfitting
        let x = self.pool.forward(self.relu.forward(self.conv3.forward(x)));

        // Conv4 : untuk menangkap object → Relu
        let x = self.relu.forward(self.conv4.forward(x));

        // Flatten then FC
        self.fc.forward(x.flatten(1, 3)) //start  1 karena itu CHW yag untuk mengubah output cnn menjadi bentuk yang bisa dibaca FC
        //hasil Flatten 166466
    }
}

/* ---------------------------- Train Step ---------------------------- */
fn train_step(
    model: &mut SimpleCNN<B>,
    images: Tensor<B, 4>,
    labels: Tensor<B, 1, Int>,
    opt: &mut impl Optimizer<SimpleCNN<B>, B>,
) -> f32 {
    let outputs = model.forward(images);
    let loss = CrossEntropyLoss::new(None, &outputs.device()).forward(outputs, labels);
    let loss_val: f32 = loss.clone().into_scalar().elem(); //menyalin loss, jadi skalar agar bisa diakses

    let grads = loss.backward(); //untuk menghitung gradien (turunan parsial) terhadap semua fungsi loss terhadapt bobot dalam jarinagan
    let grad_params = GradientsParams::from_grads(grads, &*model);
    //gradient : arah dan besar perubahan yang harus dilakukan model agar loss menjadi kecil

    *model = opt.step( 0.001, model.clone(), grad_params); //0.001 tidak terlalu besar, agar komputasi tidak terlalu lama

    loss_val
}

/* ---------------------------- Evaluation ---------------------------- */
fn evaluate(
    model: &SimpleCNN<B>,
    mut loader: impl Iterator<Item = (Tensor<B, 4>, Tensor<B, 1, Int>)>,
) -> f32 {
    let mut correct = 0.0;
    let mut total = 0.0;

    while let Some((x, y)) = loader.next() {
        let logits = model.forward(x); 
        let preds_tensor = logits.argmax(1); //posisi index terbesar disetiap row

        let preds: Vec<i64> = preds_tensor.to_data().as_slice::<i64>().unwrap().to_vec();
        let truth: Vec<i64> = y.to_data().as_slice::<i64>().unwrap().to_vec();

        for (p, t) in preds.iter().zip(truth.iter()) {
            if p == t {
                correct += 1.0;
            }
            total += 1.0;
        }
    }
    correct / total * 100.0
}

/* ---------------------------- Predict ---------------------------- */
fn predict(model: &SimpleCNN<B>, img_path: &str, classes: &[&str]) {
    let img = load_image_to_tensor(Path::new(img_path), 224);
    let logits = model.forward(img);
    let idx: i64 = logits.argmax(1).to_data().as_slice::<i64>().unwrap()[0];
    println!("Prediction: {} -> {}", img_path, classes[idx as usize]);
}

/* ---------------------------- Main ---------------------------- */
fn main() {
    let device = NdArrayDevice::default();
    let classes = ["cat", "dog"];

    let train_data = ImageDataset::new("dataset/train", 224, &classes); //resize 224
    let val_data = ImageDataset::new("dataset/val", 224, &classes);
    let test_data = ImageDataset::new("dataset/test", 224, &classes);

    let batcher = ImageBatcher {
        device: device.clone(),
    };
    let train_loader = DataLoaderBuilder::new(batcher.clone())
        .batch_size(1) //jumlah sampel data
        .shuffle(42) //mengacak urutan sampel sebelum dibagi batch
        .build(train_data);
    let val_loader = DataLoaderBuilder::new(batcher.clone())
        .batch_size(8)
        .build(val_data);
    let test_loader = DataLoaderBuilder::new(batcher.clone())
        .batch_size(1)
        .build(test_data);

    let mut model = SimpleCNN::<B>::new(&device, classes.len());
    let mut opt = AdamConfig::new().init();

    println!("Start training...");
    for epoch in 1..=3 {
        let mut loss_sum = 0.0;
        let mut n = 0;

        for (x, y) in train_loader.iter() {
            loss_sum += train_step(&mut model, x, y, &mut opt);
            n += 1;
        }
        println!("Epoch {} | Loss {:.4}", epoch, loss_sum / n as f32);

        let acc = evaluate(&model, val_loader.iter());
        println!("Val accuracy: {:.2} %", acc);
    }

    println!("=== TEST ===");
    let acc_test = evaluate(&model, test_loader.iter());
    println!("Test accuracy: {:.2} %", acc_test);

    println!("Example prediction:");
    predict(&model, "dataset\\test\\dog\\dog.96.jpg", &classes);
}
