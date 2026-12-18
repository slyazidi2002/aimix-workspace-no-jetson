package com.aimix.app;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageInfo;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;
import android.util.Log;

import androidx.core.app.NotificationCompat;
import androidx.core.app.ServiceCompat;

import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;

/**
 * Runs the AIMIX Python backend (FastAPI on 127.0.0.1:8081) inside the app, replacing the Jetson.
 *
 * A foreground service, so Android keeps it alive while the screen is off or the nurse switches app during an
 * analysis. The backend folder (code + ONNX models) ships in the APK assets under aimix_home/ and is copied once
 * to <filesDir>/aimix_home (again after every app update), because the models and the QC package read
 * ordinary files and the backend writes its session folders next to main.py.
 */
public class BackendService extends Service {
    private static final String TAG = "AIMIX-Backend";
    private static final String CHANNEL_ID = "aimix_backend";
    private static final int NOTIFICATION_ID = 1001;
    private static final String ASSET_ROOT = "aimix_home";
    private static final String FILE_LIST = ASSET_ROOT + "/filelist.txt";
    private static final long MAX_WORK_LOCK_MS = 30 * 60 * 1000L;   // safety cap for one analysis

    private static BackendService instance;
    private static int busy = 0;
    private static PowerManager.WakeLock wakeLock;
    private static volatile String bootStatus = "stopped";

    private Thread bootThread;

    public static void start(Context context) {
        Intent intent = new Intent(context, BackendService.class);
        androidx.core.content.ContextCompat.startForegroundService(context, intent);
    }

    /** "stopped" | "copying" | "starting" | "running" | "error: ..." (for logs / debugging). */
    public static String status() {
        return bootStatus;
    }

    @Override
    public void onCreate() {
        super.onCreate();
        instance = this;
        createChannel();
        int type = Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q ? ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC : 0;
        ServiceCompat.startForeground(this, NOTIFICATION_ID, buildNotification("On-device AI is ready"), type);
        PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "aimix:analysis");
        wakeLock.setReferenceCounted(false);

        bootThread = new Thread(this::boot, "aimix-backend-boot");
        bootThread.start();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        return START_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public void onDestroy() {
        try {
            if (Python.isStarted()) Python.getInstance().getModule("aimix_launcher").callAttr("stop");
        } catch (Throwable t) {
            Log.w(TAG, "stop failed", t);
        }
        synchronized (BackendService.class) {
            if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
            busy = 0;
        }
        instance = null;
        super.onDestroy();
    }

    private void boot() {
        try {
            bootStatus = "copying";
            File home = new File(getFilesDir(), ASSET_ROOT);
            long t0 = System.currentTimeMillis();
            copyBackendIfNeeded(home);
            Log.i(TAG, "backend files ready in " + (System.currentTimeMillis() - t0) + " ms: " + home);

            bootStatus = "starting";
            if (!Python.isStarted()) Python.start(new AndroidPlatform(this));
            Python.getInstance().getModule("aimix_launcher").callAttr("start", home.getAbsolutePath());
            bootStatus = "running";
        } catch (Throwable t) {
            bootStatus = "error: " + t;
            Log.e(TAG, "backend failed to start", t);
            updateNotification("On-device AI failed to start");
        }
    }

    // ---------------------------------------------------------------------------------------------------
    // Copy assets/aimix_home -> filesDir/aimix_home once per installed APK version.
    // Session data (temp_sessions/) lives in the same folder and is kept across updates.
    // ---------------------------------------------------------------------------------------------------
    private void copyBackendIfNeeded(File home) throws Exception {
        PackageInfo pi = getPackageManager().getPackageInfo(getPackageName(), 0);
        String stamp = pi.versionName + "/" + pi.lastUpdateTime;
        File stampFile = new File(home, ".installed_version");
        if (stampFile.exists() && stamp.equals(readText(stampFile))) return;

        Log.i(TAG, "copying backend files from the APK (" + stamp + ")");
        try (BufferedReader r = new BufferedReader(new InputStreamReader(getAssets().open(FILE_LIST), StandardCharsets.UTF_8))) {
            String rel;
            byte[] buf = new byte[1 << 16];
            while ((rel = r.readLine()) != null) {
                rel = rel.trim();
                if (rel.isEmpty()) continue;
                File out = new File(home, rel);
                File parent = out.getParentFile();
                if (parent != null && !parent.isDirectory() && !parent.mkdirs()) throw new IOException("mkdir " + parent);
                File part = new File(out.getPath() + ".copying");
                try (InputStream in = getAssets().open(ASSET_ROOT + "/" + rel); OutputStream os = new FileOutputStream(part)) {
                    int n;
                    while ((n = in.read(buf)) > 0) os.write(buf, 0, n);
                }
                if (!part.renameTo(out)) throw new IOException("rename " + part);
            }
        }
        try (OutputStream os = new FileOutputStream(stampFile)) {
            os.write(stamp.getBytes(StandardCharsets.UTF_8));
        }
    }

    private static String readText(File f) {
        try (InputStream in = new java.io.FileInputStream(f)) {
            byte[] b = new byte[(int) f.length()];
            int n = in.read(b);
            return new String(b, 0, Math.max(n, 0), StandardCharsets.UTF_8).trim();
        } catch (IOException e) {
            return "";
        }
    }

    // ---------------------------------------------------------------------------------------------------
    // Called from Python (aimix_launcher's middleware) around /api/compute and /api/upload_single, so the CPU
    // does not sleep in the middle of an analysis. Reference-counted by hand; capped at MAX_WORK_LOCK_MS.
    // ---------------------------------------------------------------------------------------------------
    public static synchronized void beginWork(String what) {
        busy++;
        if (wakeLock != null) wakeLock.acquire(MAX_WORK_LOCK_MS);
        if (busy == 1 && instance != null) instance.updateNotification("AIMIX analysis running…");
    }

    public static synchronized void endWork() {
        busy = Math.max(0, busy - 1);
        if (busy == 0) {
            if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
            if (instance != null) instance.updateNotification("On-device AI is ready");
        }
    }

    private void createChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            NotificationChannel ch = new NotificationChannel(CHANNEL_ID, "On-device AI",
                    NotificationManager.IMPORTANCE_LOW);
            ch.setDescription("Shown while the AIMIX analysis engine runs on this phone");
            getSystemService(NotificationManager.class).createNotificationChannel(ch);
        }
    }

    private Notification buildNotification(String text) {
        return new NotificationCompat.Builder(this, CHANNEL_ID)
                .setContentTitle("AIMIX")
                .setContentText(text)
                .setSmallIcon(R.mipmap.ic_launcher)
                .setOngoing(true)
                .setPriority(NotificationCompat.PRIORITY_LOW)
                .build();
    }

    private void updateNotification(String text) {
        NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        if (nm != null) nm.notify(NOTIFICATION_ID, buildNotification(text));
    }
}
