import { describe, expect, it } from "vitest";

import {
  detectProviderFromUrl as detectProvider,
  validatePublicLinkUrl,
} from "./document-sources/providers";

describe("cloud public link detection", () => {
  it("detects supported providers", () => {
    expect(detectProvider("https://drive.google.com/drive/folders/abc")).toBe("drive");
    expect(detectProvider("https://www.dropbox.com/scl/fo/abc")).toBe("dropbox");
    expect(detectProvider("https://1drv.ms/f/s!abc")).toBe("onedrive");
  });

  it("rejects unsupported links", () => {
    expect(detectProvider("https://example.com/folder")).toBeNull();
    expect(detectProvider("not a url")).toBeNull();
  });
});

describe("shared link validation", () => {
  it("requires a URL", () => {
    expect(validatePublicLinkUrl("")).toEqual({
      error: "Paste a link to a shared folder or file.",
    });
  });

  it("requires an http(s) URL", () => {
    expect(validatePublicLinkUrl("drive.google.com/folders/abc")).toEqual({
      error: "That doesn't look like a link. It should start with https://",
    });
  });

  it("rejects unsupported hosts", () => {
    expect(validatePublicLinkUrl("https://example.com/folder")).toEqual({
      error: "Only Google Drive, Dropbox, and OneDrive links are supported.",
    });
  });

  it("accepts a supported provider URL", () => {
    expect(validatePublicLinkUrl("https://drive.google.com/drive/folders/abc")).toEqual({
      provider: "drive",
    });
  });
});
