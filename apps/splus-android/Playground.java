package org.enlunilabs.littlesplus;

import android.app.Activity;
import android.os.Bundle;
import android.webkit.JavascriptInterface;
import android.webkit.WebView;
import android.webkit.WebViewClient;

public final class Playground extends Activity {
    static { System.loadLibrary("littlesplus"); }
    private WebView view;
    public native String command(String operation, double value);

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        view = new WebView(this);
        view.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView page, String url) {
                return true;
            }
        });
        view.getSettings().setJavaScriptEnabled(true);
        view.getSettings().setAllowFileAccess(false);
        view.getSettings().setAllowContentAccess(false);
        view.addJavascriptInterface(new Object() {
            @JavascriptInterface public String send(String operation, double value) {
                return command(operation, value);
            }
        }, "AnimalNative");
        setContentView(view);
        view.loadUrl("file:///android_asset/playground.html");
    }

    @Override protected void onPause() {
        super.onPause();
        view.onPause();
        view.pauseTimers();
    }

    @Override protected void onResume() {
        super.onResume();
        view.resumeTimers();
        view.onResume();
    }
}
