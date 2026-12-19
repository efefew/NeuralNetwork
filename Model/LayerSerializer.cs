using System.IO;

namespace NeuralNetwork.Model
{
    internal static class LayerSerializer
    {
        public static ILayer ReadFrom(BinaryReader reader)
        {
            LayerType type = (LayerType)reader.ReadInt32();
            return type switch
            {
                LayerType.Dense => DenseLayer.ReadPayload(reader),
                LayerType.Dropout => DropoutLayer.ReadPayload(reader),
                LayerType.BatchNorm => BatchNormLayer.ReadPayload(reader),
                LayerType.LayerNorm => LayerNormLayer.ReadPayload(reader),
                LayerType.Residual => ResidualLayer.ReadPayload(reader),
                _ => throw new InvalidDataException($"Unknown layer type: {type}."),
            };
        }
    }
}