using Excel;
using NeuralNetwork.Model;

namespace NeuralNetwork.Main
{
    public static partial class Program
    {
        public static void Main()
        {

            const string MODEL_NAME = "r2";
            Logger.Set();
            Message.Log("Больше размер модели, эпох, батчей. Минимальный learningRate");
            (Dataset trainData, Dataset testData) = LoadDataset("results.csv", 17, 2);
            int countInput = trainData.Inputs[0].Length;
            int countOutput = trainData.Targets[0].Length;

            NeuralNet model = new ModelBuilder(inputSize: countInput, "model")
                .WithSeed(42)
                .WithExecutionDevice(ExecutionDevice.CpuAndGpu)
                .AddMishLayer(256)
                .AddSwishLayer(256)
                .AddSwishLayer(128)
                .AddSwishLayer(64)
                .AddLinearOutput(countOutput)
                .Build();

            (double[][] scaledInputs, double[][] scaledTargets) = GetDataScalers(trainData.Inputs, trainData.Targets, model);
            Train(scaledInputs, scaledTargets, model, 200, 4096, 0.002, 0.00001);
            Test(testData, model);
        }
    }
}
