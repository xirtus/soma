// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SomaBar",
    defaultLocalization: "en",
    platforms: [
        .macOS(.v13)
    ],
    products: [
        .executable(name: "SomaBar", targets: ["SomaBar"])
    ],
    targets: [
        .executableTarget(
            name: "SomaBar",
            path: "Sources/SomaBar",
            resources: [
                .copy("Resources")
            ]
        ),
        .testTarget(
            name: "SomaBarTests",
            dependencies: ["SomaBar"],
            path: "Tests/SomaBarTests"
        )
    ]
)
