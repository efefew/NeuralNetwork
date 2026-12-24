using System;
using System.IO;

internal static class Logger
{
    private const string PATH = "log.txt";
    /// <summary>
    ///     Создание лога
    /// </summary>
    /// <param name="message">Текст сообщения</param>
    public static void Write(string message)
    {
        message ??= "";
        try
        {
            string timestamp = DateTime.Now.ToString("H:mm:ss");
            string logLine = $"[{timestamp}] {message}";

            using StreamWriter writer = new(PATH, true);
            writer.WriteLine(logLine);
        }
        catch { }
    }
}