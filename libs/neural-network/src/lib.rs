use rand::{ Rng, RngCore };

#[derive(Debug)]
struct Neuron{
    bias: f32,
    weights: Vec<f32>,
}

impl Neuron{
    fn propagate(&self, inputs: &[f32]) -> f32 {
        assert_eq!(inputs.len(), self.weights.len());
        
        let output = inputs
        .iter()
        .zip(&self.weights)
        .map(|(input, weight)| input * weight)
        .sum::<f32>();
    
    (self.bias + output).max(0.0)
    }

    fn random(rng: &mut dyn RngCore, input_size: usize) -> Self {
        let bias = rng.gen_range(-1.0..=1.0);
        let weights = (0..input_size)
            .map(|_| rng.gen_range(-1.0..=1.0))
            .collect();

        Self { bias, weights }
    }
}

#[derive(Debug)]
struct Layer{
    neurons: Vec<Neuron>,
}

impl Layer{
    fn propagate(&self, inputs: Vec<f32>) -> Vec<f32> {
        self.neurons
            .iter()
            .map(|neuron| neuron.propagate(&inputs))
            .collect()
    }

    fn random(rng: &mut dyn RngCore, input_size: usize, output_size: usize) -> Self {
        let neurons = (0..output_size)
            .map(|_| Neuron::random(rng, input_size))
            .collect();

        Self { neurons }
    }
}

#[derive(Debug)]
pub struct LayerTopology {
    pub neurons: usize,
}

#[derive(Debug)]
pub struct Network{
    layers: Vec<Layer>,
}

impl Network{
    pub fn new(layers: Vec<Layer>) -> Self {
        Self { layers }
    }
    
    // window is the part between two layers i.e., where synapse lies
    pub fn random(rng: &mut dyn RngCore,layers_of_neurons: &[LayerTopology]) -> Self {
        let layers = layers_of_neurons
            .windows(2)
            .map(|window| Layer::random(rng, window[0].neurons, window[1].neurons))
            .collect();

        Self { layers }
    }
    
    pub fn propagate(&self, inputs: Vec<f32>) -> Vec<f32> {
        let result = self.layers
            .iter()
            .fold(inputs, |inputs, layer| layer.propagate(inputs));

        result
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn random() {
        let mut rng = ChaCha8Rng::from_seed(Default::default());

        let neuron = Neuron::random(&mut rng, 4);

        assert_eq!(neuron.bias, -0.6255188);
        assert_eq!(neuron.weights, &[0.67383957, 0.8181262, 0.26284897, 0.5238807]);
    }

    #[test]
    fn propagate() {
        todo!()
    }
}