using System;
using System.Globalization;

using NeuralNetwork.Excel;
using NeuralNetwork.Model;

namespace NeuralNetwork.Main
{
    internal static partial class Program
    {
        public static (NeuralNet model, DataScaler inScaler, DataScaler outScaler) Load(string modelName)
        {
            NeuralNet loadedModel = NeuralNet.Load($"{modelName}.nn");
            DataScaler loadedInScaler = DataScaler.Load($"input_{modelName}.bin");
            DataScaler loadedOutScaler = DataScaler.Load($"target_{modelName}.bin");
            return (loadedModel, loadedInScaler, loadedOutScaler);
        }

        public static double[] Run(double[] input, NeuralNet model, DataScaler inScaler, DataScaler outScaler)
        {
            double[] normInput = inScaler.Transform(input);
            double[] normPred = model.Predict(normInput);
            return outScaler.InverseTransform(normPred);
        }
        public static double[] Run(double[] input, string modelName)
        {
            (NeuralNet model, DataScaler inScaler, DataScaler outScaler) = Load(modelName);
            double[] normInput = inScaler.Transform(input);
            double[] normPred = model.Predict(normInput);
            return outScaler.InverseTransform(normPred);
        }
        public static void RunNeuralNetwork()
        {
            string filePath = "results.csv";
            Dataset allData;

            using (ConsoleProgressBar loadProgress = new("Чтение датасета"))
            {
                allData = ExcelData.LoadFromCsv(
                    filePath: filePath,
                    inputColumnsCount: 17,
                    outputColumnsCount: 2,
                    onProgress: (cur, tot) => loadProgress.Report(cur, tot));
            }

            (Dataset trainData, Dataset testData) = allData.ShuffleAndSplit(testRatio: 0.2, seed: 42);
            Console.WriteLine($"Загружено примеров: всего={allData.SampleCount}, train={trainData.SampleCount}, test={testData.SampleCount}");

            string modelName = "hen_surrogate_model";
            Train(trainData.Inputs, trainData.Targets, modelName);
            Test(testData.Inputs, testData.Targets, modelName, new string[] { "xArr", "sumArr" });
        }
        public static void Test(double[][] inputs, double[][] targets, string modelName, string[] outputNames, int previewCount = 5)
        {
            (NeuralNet model, DataScaler inScaler, DataScaler outScaler) = Load(modelName);

            double[][] normInputs = inScaler.Transform(inputs);
            double[][] normPreds = CalculateTests(model, normInputs);

            PreviewTests(targets, outScaler, inputs.Length, normPreds, previewCount);
            SaveTest(inputs, targets, normPreds, outScaler, modelName, outputNames);
        }

        public static void Train(double[][] inputs, double[][] targets, string modelName)
        {
            int countInput = inputs[0].Length;
            int countOutput = targets[0].Length;
            GetDataScalers(inputs, targets, modelName, out double[][] scaledInputs, out double[][] scaledTargets);

            NeuralNet model = new ModelBuilder(inputSize: countInput)
                .WithSeed(42)
                .WithExecutionDevice(ExecutionDevice.CpuAndGpu)
                .AddMishLayer(128)
                .AddSwishLayer(128)
                .AddSwishLayer(64)
                .AddLinearOutput(countOutput)
                .Build();

            ModelCheckpoint checkpoint = new(model, modelName);

            RunTrain(scaledInputs, scaledTargets, model, checkpoint, 80, 2048, 0.002, 0.00005);
        }
    }
}