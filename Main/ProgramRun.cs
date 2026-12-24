using NeuralNetwork.Excel;
using NeuralNetwork.Model;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace NeuralNetwork.Main
{
    internal static partial class Program
    {
        private static double[][] CalculateTests(NeuralNet model, double[][] normInputs)
        {
            using ConsoleProgressBar predictProgress = new("Расчёт прогнозов");
            double[][] normPreds = model.PredictBatch(
                normInputs,
                onProgress: (current, total) => predictProgress.Report(current, total, showEta: true));

            return normPreds;
        }

        private static string FormatVector(double[] values)
        {
            string[] parts = new string[values.Length];
            for (int i = 0; i < values.Length; i++)
            {
                parts[i] = values[i].ToString("F3", CultureInfo.InvariantCulture);
            }

            return string.Join(", ", parts);
        }

        private static void GetDataScalers(double[][] inputs, double[][] targets, string modelName, out double[][] scaledInputs, out double[][] scaledTargets)
        {
            int countInput = inputs[0].Length;
            int countOutput = targets[0].Length;
            DataScaler inputScaler = new(featureCount: countInput, ScalingMode.MinMaxMinusOneToOne);
            DataScaler targetScaler = new(featureCount: countOutput, ScalingMode.MinMaxZeroToOne);

            scaledInputs = inputScaler.FitTransform(inputs);
            scaledTargets = targetScaler.FitTransform(targets);
            inputScaler.Save($"input_{modelName}.bin");
            targetScaler.Save($"target_{modelName}.bin");
        }

        private static void PreviewTests(double[][] targets, DataScaler loadedOutScaler, int sampleCount, double[][] normPreds, int previewCount)
        {
            int outputCount = targets[0].Length;
            double[] sumAbsError = new double[outputCount];
            double[] sumSqError = new double[outputCount];
            double[] maxAbsError = new double[outputCount];
            double[] sumRelErrorPct = new double[outputCount];
            int[] validRelCount = new int[outputCount];
            previewCount = Math.Min(5, sampleCount);
            Console.WriteLine($"\n--- Примеры прогнозов (первые {previewCount} из {sampleCount}) ---");

            for (int i = 0; i < sampleCount; i++)
            {
                double[] realPred = loadedOutScaler.InverseTransform(normPreds[i]);
                double[] actual = targets[i];

                for (int j = 0; j < outputCount; j++)
                {
                    double diff = realPred[j] - actual[j];
                    double absErr = Math.Abs(diff);

                    sumAbsError[j] += absErr;
                    sumSqError[j] += diff * diff;
                    if (absErr > maxAbsError[j])
                    {
                        maxAbsError[j] = absErr;
                    }

                    if (Math.Abs(actual[j]) > 1e-9)
                    {
                        sumRelErrorPct[j] += absErr / Math.Abs(actual[j]) * 100.0;
                        validRelCount[j]++;
                    }
                }

                if (i < previewCount)
                {
                    Console.WriteLine($"[{i}] Прогноз: [{FormatVector(realPred)}] | Эталон: [{FormatVector(actual)}]");
                }
            }

            Console.WriteLine($"\n--- Итоговые метрики качества на тестовой выборке ({sampleCount} примеров) ---");
            double totalMse = 0.0;
            double totalMae = 0.0;

            for (int j = 0; j < outputCount; j++)
            {
                double mae = sumAbsError[j] / sampleCount;
                double rmse = Math.Sqrt(sumSqError[j] / sampleCount);
                double mape = validRelCount[j] > 0 ? sumRelErrorPct[j] / validRelCount[j] : 0.0;

                totalMse += sumSqError[j] / sampleCount;
                totalMae += mae;

                Console.WriteLine(
                    $"Выход #{j + 1}: MAE = {mae:F4} | RMSE = {rmse:F4} | MaxErr = {maxAbsError[j]:F4} | MAPE = {mape:F2}%");
            }

            Console.WriteLine($"Общий средний MAE: {totalMae / outputCount:F4} | Общий MSE: {totalMse / outputCount:F4}");
        }

        private static void RunTrain(double[][] scaledInputs, double[][] scaledTargets, NeuralNet model, ModelCheckpoint checkpoint, int totalEpochs, int batchSize, double learningRate, double? minLearningRate = null, int seed = 42)
        {
            using (ConsoleProgressBar trainProgress = new("Обучение модели"))
            {
                model.Fit(
                    inputs: scaledInputs,
                    targets: scaledTargets,
                    epochs: totalEpochs,
                    learningRate: learningRate,
                    batchSize: batchSize,
                    onBatchEnd: (epoch, epochs, batch, totalBatches, batchLoss) =>
                    {
                        trainProgress.ReportTrainingStep(epoch, epochs, batch, totalBatches, batchLoss, checkpoint.BestLoss);
                    },
                    onEpochEnd: (epoch, loss) =>
                    {
                        _ = checkpoint.OnEpochEnd(epoch, loss);
                    },
                    shuffleEachEpoch: true,
                    optimizer: OptimizerType.Adam,
                    seed: seed,
                    minLearningRate: minLearningRate);
            }

            Console.WriteLine($"Чекпоинт: лучшая модель сохранена на эпохе {checkpoint.BestEpoch} (Best Loss = {checkpoint.BestLoss:F6}, сохранений: {checkpoint.SaveCount}).");
        }

        private static void SaveTest(double[][] inputs, double[][] targets, double[][] normPreds, DataScaler loadedOutScaler, string modelName, string[] outputNames)
        {
            double[][] realPreds = new double[normPreds.Length][];
            for (int i = 0; i < normPreds.Length; i++)
            {
                realPreds[i] = loadedOutScaler.InverseTransform(normPreds[i]);
            }

            string reportPath = $"{modelName}_test_report.csv";
            using (ConsoleProgressBar exportProgress = new("Экспорт отчёта CSV"))
            {
                TestReportExporter.ExportToCsv(
                    filePath: reportPath,
                    inputs: inputs,
                    actualTargets: targets,
                    predictedTargets: realPreds,
                    delimiter: ';',
                    outputNames: outputNames,
                    onProgress: (cur, tot) => exportProgress.Report(cur, tot));
            }

            Console.WriteLine($"Подробный отчёт сохранён в файл: {reportPath}");
        }
        private static (Dataset trainData, Dataset testData) LoadDataset(string filePath, int inputColumnsCount, int outputColumnsCount, int shiftOutput = 0)
        {
            Dataset allData;

            using (ConsoleProgressBar loadProgress = new("Чтение датасета"))
            {
                allData = ExcelData.LoadFromCsv(
                    filePath: filePath,
                    inputColumnsCount: inputColumnsCount,
                    outputColumnsCount: outputColumnsCount,
                    shiftOutput: shiftOutput,
                    onProgress: (cur, tot) => loadProgress.Report(cur, tot));
            }

            (Dataset trainData, Dataset testData) = allData.ShuffleAndSplit(testRatio: 0.2, seed: 42);
            Message.Normal($"Загружено примеров: всего={allData.SampleCount}, train={trainData.SampleCount}, test={testData.SampleCount}");
            return (trainData, trainData);
        }
        
    }
}
