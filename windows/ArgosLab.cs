// Windows desktop entry point. No PATH search and no command interpreter.
using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Runtime.InteropServices;

internal static class ArgosLab {
    [DllImport("kernel32.dll")] private static extern uint GetConsoleProcessList(uint[] ids, uint length);
    [DllImport("kernel32.dll")] private static extern bool FreeConsole();
    [DllImport("user32.dll", CharSet=CharSet.Unicode)]
    private static extern int MessageBox(IntPtr hwnd, string message, string title, uint type);
    private static string Quote(string value) {
        var result = new StringBuilder("\"");
        int n = 0;
        foreach (char c in value) {
            if (c == '\\') { n++; continue; }
            if (c == '"') result.Append('\\', n * 2 + 1);
            else result.Append('\\', n);
            result.Append(c);
            n = 0;
        }
        return result.Append('\\', n * 2).Append('"').ToString();
    }

    public static int Main(string[] arguments) {
        var root = AppDomain.CurrentDomain.BaseDirectory;
        bool desktop = arguments.Length == 0 || arguments[arguments.Length - 1] == "--tray"
            || arguments[arguments.Length - 1] == "ui" || arguments[arguments.Length - 1] == "--datasets";
        // Explorer gives us our own console. Never hide the calling shell.
        bool detached = desktop && GetConsoleProcessList(new uint[2], 2) == 1 && FreeConsole();
        var info = new ProcessStartInfo();
        info.FileName = Path.Combine(root, "runtime", "python.exe");
        info.UseShellExecute = false;
        info.CreateNoWindow = detached;
        string args = "-I -B -X utf8 " + Quote(Path.Combine(root, "start.py"));
        foreach (string argument in arguments) args += " " + Quote(argument);
        info.Arguments = args;
        try {
            using (var app = Process.Start(info)) {
                app.WaitForExit();
                if (app.ExitCode != 0 && detached)
                    MessageBox(IntPtr.Zero, "ARGOS Lab을 시작하지 못했습니다. 터미널에서 ArgosLab.exe ui --no-tray로 실행해 설정을 확인하세요.", "ARGOS Lab", 16);
                return app.ExitCode;
            }
        } catch (Exception ex) {
            if (detached) MessageBox(IntPtr.Zero, ex.Message, "ARGOS Lab", 16);
            Console.Error.WriteLine("ArgosLab startup failed. " + ex.Message);
            return 1;
        }
    }
}
