package main

import (
	"fmt"
	"os"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Println("aegis CLI v0.1.0")
		fmt.Println("Usage: aegis <version|status>")
		return
	}
	switch os.Args[1] {
	case "version":
		fmt.Println("aegis v0.1.0 (control-plane skeleton)")
	default:
		fmt.Printf("unknown subcommand: %s\n", os.Args[1])
		os.Exit(1)
	}
}
