// Windows desktop entry point. No PATH search and no command interpreter.
using System;
using System.Diagnostics;
using System.IO;
using System.Text;

internal static class ArgosLab {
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
        var info = new ProcessStartInfo();
        info.FileName = Path.Combine(root, "runtime", "python.exe");
        info.UseShellExecute = false;
        string args = "-I -B -X utf8 " + Quote(Path.Combine(root, "start.py"));
        foreach (string argument in arguments) args += " " + Quote(argument);
        info.Arguments = args;
        try {
            using (var app = Process.Start(info)) {
                app.WaitForExit();
                return app.ExitCode;
            }
        } catch (Exception ex) {
            Console.Error.WriteLine("ArgosLab startup failed. " + ex.Message);
            return 1;
        }
    }
}
