package org.enlunilabs.buddymonitor;

import android.app.Activity;
import android.os.Bundle;
import android.view.ViewGroup;
import android.webkit.WebResourceRequest;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.LinearLayout;

public final class Monitor extends Activity {
    private static final String HOST = "desktop-m3gtp15.tail145c7d.ts.net";
    private static final int PORT = 8443;
    private static final String URL = "https://" + HOST + ":" + PORT + "/";
    private WebView web;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        Button reload = new Button(this);
        reload.setText("Refresh Buddy dashboard");
        layout.addView(reload);
        web = new WebView(this);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setAllowFileAccess(false);
        web.getSettings().setAllowContentAccess(false);
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                android.net.Uri uri = request.getUrl();
                return !"https".equals(uri.getScheme()) || !HOST.equals(uri.getHost()) || uri.getPort() != PORT;
            }
        });
        layout.addView(web,new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,0,1));
        reload.setOnClickListener(v -> web.loadUrl(URL));
        setContentView(layout);
    }

    @Override protected void onResume() {
        super.onResume();
        web.onResume();
        web.loadUrl(URL);
    }

    @Override protected void onPause() {
        web.onPause();
        super.onPause();
    }
}
