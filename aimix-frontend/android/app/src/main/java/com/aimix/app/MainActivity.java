package com.aimix.app;

import android.content.Intent;
import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        // The AI backend (formerly on the Jetson) runs in this app: start it as early as possible.
        // The web app polls /api/health until it answers.
        startBackend();
    }

    @Override
    public void onResume() {
        super.onResume();
        // Android 12+ refuses to start a foreground service while the app is not visible (e.g. launched with the
        // screen locked, or restarted in the background after a low-memory kill). Starting again each time the
        // app comes to the front covers that; when the service already runs this only delivers a no-op command.
        startBackend();
    }

    private void startBackend() {
        try {
            BackendService.start(this);
        } catch (Exception e) {     // ForegroundServiceStartNotAllowedException: retried at the next onResume
            android.util.Log.w("AIMIX-Backend", "backend not started yet: " + e);
        }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        String action = intent.getAction();
        String type = intent.getType();
        if ((Intent.ACTION_SEND.equals(action) || Intent.ACTION_SEND_MULTIPLE.equals(action)) && type != null) {
            bridge.getActivity().setIntent(intent);
            bridge.eval("window.dispatchEvent(new Event('sendIntentReceived'))", value -> {});
        }
    }
}
