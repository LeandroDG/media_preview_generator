/* Preloaded into the FFmpeg of a file check on an Intel GPU (media_preview_generator/integrity/decode.py).
 *
 * The driver reports a damaged frame when the frame is waited for. FFmpeg ends the whole decode at the first one; this
 * writes a line for it and lets FFmpeg go on. Every other status reaches FFmpeg as it is.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>

#define DECODING_ERROR 0x17 /* VA_STATUS_ERROR_DECODING_ERROR */

int vaSyncSurface(void *display, unsigned int surface) {
    static int (*real)(void *, unsigned int);
    if (!real) real = (int (*)(void *, unsigned int))dlsym(RTLD_NEXT, "vaSyncSurface");
    int status = real(display, surface);
    if (status != DECODING_ERROR) return status;
    fputs("[vacheck] [error] damaged frame\n", stderr);
    return 0;
}
