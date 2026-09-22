"""Quick test script for Laravel regex."""

import re
import sys
sys.path.insert(0, '.')

routes_php = '''<?php
use App\\Http\\Controllers\\UserController;
use App\\Http\\Controllers\\AdminController;

Route::get('/', function () {
    return view('welcome');
});

Route::get('/users', [UserController::class, 'index'])->name('users.index');
Route::post('/users', [UserController::class, 'store'])->middleware('auth');

Route::middleware(['auth', 'auth.role:admin,superadmin'])->group(function () {
    Route::get('/admin', [AdminController::class, 'index']);
    Route::delete('/admin/users/{id}', [AdminController::class, 'destroy']);
});

Route::apiResource('posts', PostController::class);
'''

from src.frameworks.extractors.laravel import LaravelExtractor
from src.frameworks.symbols import FrameworkInfo

extractor = LaravelExtractor()
fw_info = FrameworkInfo(name="laravel", language="php", version="10.x", confidence=1.0)

print("Testing Laravel route extraction...")
print(f"Input length: {len(routes_php)} chars")

# Test the regex directly
print("\nTesting ROUTE_PATTERN directly:")
for match in extractor.ROUTE_PATTERN.finditer(routes_php):
    print(f"  Found: method={match.group(1)}, url={match.group('url')}")

print("\nTesting full extraction:")
symbols = extractor.extract("routes/web.php", routes_php, fw_info)
print(f"Total symbols: {len(symbols)}")

for sym in symbols:
    meta = sym.metadata or {}
    print(f"  {sym.symbol_type.value}: {sym.name} - {meta}")
