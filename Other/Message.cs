using System;

internal static class Message
{
    public enum TypeMessage
    {
        Normal,
        Warning,
        Log,
        Done,
        Error
    }
    public static Action<string, TypeMessage> OnMessage;
    public static void Normal(string message)
    {
        OnMessage?.Invoke(message, TypeMessage.Normal);
    }
    public static void Log(string message)
    {
        OnMessage?.Invoke(message, TypeMessage.Log);
        Logger.Write(message);
    }
    public static void Warning(string message)
    {
        OnMessage?.Invoke(message, TypeMessage.Warning);
    }
    public static void Done(string message)
    {
        OnMessage?.Invoke(message, TypeMessage.Done);
    }
    public static void Error(string message)
    {
        OnMessage?.Invoke(message, TypeMessage.Error);
    }
}