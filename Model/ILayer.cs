using System;
using System.IO;

namespace NeuralNetwork.Model
{
    public enum LayerType
    {
        Dense = 0,
        Dropout = 1,
        BatchNorm = 2,
        LayerNorm = 3,
        Residual = 4
    }

    public interface ILayer
    {
        int InputSize { get; }
        int OutputSize { get; }
        LayerType Type { get; }

        void ApplyGradients(
            double learningRate,
            int batchSize,
            OptimizerType optimizer = OptimizerType.Sgd,
            long timeStep = 1,
            double beta1 = 0.9,
            double beta2 = 0.999,
            double epsilon = 1e-8,
            double weightDecay = 0.0);

        double[] BackwardAndAccumulate(
            double[] lastInputs,
            double[] lastPreActivations,
            double[] outputGradients,
            object? syncLock = null);

        double[] Forward(double[] inputs, bool useParallel = true, bool isTraining = false, Random? random = null);

        void ForwardWithCache(
            double[] inputs,
            double[] preActivations,
            double[] outputs,
            bool isTraining = true,
            Random? random = null);

        void ResetOptimizerState();

        void WriteTo(BinaryWriter writer);
    }
}